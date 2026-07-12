"""SQLite trace store: WAL mode, code-managed migrations, query filters.

The schema denormalizes hot LLM attributes (model, tokens, cost, route) into
columns on ``spans`` so analytics can run as plain SQL; everything else stays
in the ``attributes`` JSON blob. Migrations are ordered SQL scripts applied by
comparing ``PRAGMA user_version`` — adding a migration is appending to
:data:`MIGRATIONS`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any

from llmscope.trace import Trace

MIGRATIONS: list[str] = [
    # v1: initial schema
    """
    CREATE TABLE traces (
        trace_id   TEXT PRIMARY KEY,
        name       TEXT NOT NULL,
        start_time REAL,
        end_time   REAL,
        metadata   TEXT NOT NULL DEFAULT '{}'
    );
    CREATE TABLE spans (
        span_id        TEXT PRIMARY KEY,
        trace_id       TEXT NOT NULL REFERENCES traces(trace_id),
        parent_id      TEXT,
        name           TEXT NOT NULL,
        kind           TEXT NOT NULL,
        start_time     REAL NOT NULL,
        end_time       REAL,
        duration_ms    REAL,
        status         TEXT NOT NULL DEFAULT 'ok',
        status_message TEXT,
        model          TEXT,
        route          TEXT,
        input_tokens   INTEGER,
        output_tokens  INTEGER,
        cost_usd       REAL,
        prompt         TEXT,
        completion     TEXT,
        attributes     TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX idx_spans_trace ON spans(trace_id);
    CREATE INDEX idx_spans_time ON spans(start_time);
    CREATE INDEX idx_spans_model_time ON spans(model, start_time);
    CREATE INDEX idx_spans_kind_time ON spans(kind, start_time);
    CREATE INDEX idx_spans_status ON spans(status);
    """,
    # v2: guardrail/quality annotations
    """
    CREATE TABLE annotations (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        span_id  TEXT NOT NULL REFERENCES spans(span_id),
        check_name TEXT NOT NULL,
        severity TEXT NOT NULL,
        detail   TEXT NOT NULL
    );
    CREATE INDEX idx_annotations_span ON annotations(span_id);
    CREATE INDEX idx_annotations_check ON annotations(check_name);
    """,
    # v3: alert lifecycle history
    """
    CREATE TABLE alert_events (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_name   TEXT NOT NULL,
        state       TEXT NOT NULL,
        value       REAL,
        threshold   REAL,
        message     TEXT NOT NULL,
        occurred_at REAL NOT NULL
    );
    CREATE INDEX idx_alert_events_rule ON alert_events(rule_name, occurred_at);
    """,
]

_HOT_COLUMNS = (
    "model",
    "route",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "prompt",
    "completion",
)


class TraceStore:
    """Thread-safe SQLite-backed storage for traces, spans, and annotations."""

    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._migrate()

    def _migrate(self) -> None:
        current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        for version, script in enumerate(MIGRATIONS, start=1):
            if version > current:
                self._conn.executescript(script)
                self._conn.execute(f"PRAGMA user_version = {version}")
        self._conn.commit()

    @property
    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- writes ------------------------------------------------------------

    def insert_traces(self, traces: list[Trace]) -> int:
        """Insert traces and their spans; returns the number of spans written."""
        span_count = 0
        with self._lock:
            for trace in traces:
                self._conn.execute(
                    "INSERT OR REPLACE INTO traces "
                    "(trace_id, name, start_time, end_time, metadata) VALUES (?, ?, ?, ?, ?)",
                    (
                        trace.trace_id,
                        trace.name,
                        trace.start_time,
                        trace.end_time,
                        json.dumps(trace.metadata),
                    ),
                )
                for span in trace.spans:
                    attrs = dict(span.attributes)
                    hot = {col: attrs.pop(col, None) for col in _HOT_COLUMNS}
                    self._conn.execute(
                        "INSERT OR REPLACE INTO spans (span_id, trace_id, parent_id, name, kind,"
                        " start_time, end_time, duration_ms, status, status_message, model, route,"
                        " input_tokens, output_tokens, cost_usd, prompt, completion, attributes)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            span.span_id,
                            span.trace_id,
                            span.parent_id,
                            span.name,
                            span.kind,
                            span.start_time,
                            span.end_time,
                            span.duration_ms,
                            span.status,
                            span.status_message,
                            hot["model"],
                            hot["route"],
                            hot["input_tokens"],
                            hot["output_tokens"],
                            hot["cost_usd"],
                            hot["prompt"],
                            hot["completion"],
                            json.dumps(attrs),
                        ),
                    )
                    span_count += 1
                    for ann in span.annotations:
                        self._conn.execute(
                            "INSERT INTO annotations (span_id, check_name, severity, detail)"
                            " VALUES (?, ?, ?, ?)",
                            (span.span_id, ann.check, ann.severity, ann.detail),
                        )
            self._conn.commit()
        return span_count

    def add_annotation(self, span_id: str, check: str, severity: str, detail: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO annotations (span_id, check_name, severity, detail)"
                " VALUES (?, ?, ?, ?)",
                (span_id, check, severity, detail),
            )
            self._conn.commit()

    def record_alert_event(
        self,
        rule_name: str,
        state: str,
        value: float | None,
        threshold: float,
        message: str,
        occurred_at: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO alert_events (rule_name, state, value, threshold, message,"
                " occurred_at) VALUES (?, ?, ?, ?, ?, ?)",
                (rule_name, state, value, threshold, message, occurred_at),
            )
            self._conn.commit()

    # -- reads -------------------------------------------------------------

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def list_traces(
        self,
        since: float | None = None,
        until: float | None = None,
        name: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if since is not None:
            clauses.append("t.start_time >= ?")
            params.append(since)
        if until is not None:
            clauses.append("t.start_time < ?")
            params.append(until)
        if name is not None:
            clauses.append("t.name = ?")
            params.append(name)
        if status is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM spans s WHERE s.trace_id = t.trace_id AND s.status = ?)"
            )
            params.append(status)
        sql = (
            "SELECT t.trace_id, t.name, t.start_time, t.end_time, t.metadata,"
            " (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.trace_id) AS span_count,"
            " (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.trace_id"
            "   AND s.status = 'error') AS error_count,"
            " (SELECT SUM(s.cost_usd) FROM spans s WHERE s.trace_id = t.trace_id) AS cost_usd"
            f" FROM traces t WHERE {' AND '.join(clauses)}"
            " ORDER BY t.start_time DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        rows = self.query(sql, tuple(params))
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item["metadata"])
            result.append(item)
        return result

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM traces WHERE trace_id = ?", (trace_id,))
        if not rows:
            return None
        trace = dict(rows[0])
        trace["metadata"] = json.loads(trace["metadata"])
        trace["spans"] = self.list_spans(trace_id=trace_id, limit=10_000)
        return trace

    def list_spans(
        self,
        trace_id: str | None = None,
        kind: str | None = None,
        model: str | None = None,
        status: str | None = None,
        route: str | None = None,
        since: float | None = None,
        until: float | None = None,
        min_latency_ms: float | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        filters: list[tuple[str, Any]] = [
            ("trace_id = ?", trace_id),
            ("kind = ?", kind),
            ("model = ?", model),
            ("status = ?", status),
            ("route = ?", route),
            ("start_time >= ?", since),
            ("start_time < ?", until),
            ("duration_ms >= ?", min_latency_ms),
        ]
        for clause, value in filters:
            if value is not None:
                clauses.append(clause)
                params.append(value)
        sql = (
            f"SELECT * FROM spans WHERE {' AND '.join(clauses)}"
            " ORDER BY start_time ASC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        rows = self.query(sql, tuple(params))
        spans = []
        for row in rows:
            span = dict(row)
            span["attributes"] = json.loads(span["attributes"])
            span["annotations"] = [
                dict(a)
                for a in self.query(
                    "SELECT check_name, severity, detail FROM annotations WHERE span_id = ?",
                    (span["span_id"],),
                )
            ]
            spans.append(span)
        return spans

    def list_annotations(self, check: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if check is not None:
            rows = self.query(
                "SELECT a.*, s.trace_id, s.name AS span_name FROM annotations a"
                " JOIN spans s ON s.span_id = a.span_id"
                " WHERE a.check_name = ? ORDER BY a.id DESC LIMIT ?",
                (check, limit),
            )
        else:
            rows = self.query(
                "SELECT a.*, s.trace_id, s.name AS span_name FROM annotations a"
                " JOIN spans s ON s.span_id = a.span_id ORDER BY a.id DESC LIMIT ?",
                (limit,),
            )
        return [dict(r) for r in rows]

    def list_alert_events(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT * FROM alert_events ORDER BY occurred_at DESC, id DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]
