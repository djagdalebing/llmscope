"""Store internals: migrations, WAL, hot-column extraction, annotations."""

from __future__ import annotations

import sqlite3

from tests.conftest import make_llm_trace

from llmscope.store import MIGRATIONS, TraceStore


def test_migrations_apply_incrementally(tmp_path) -> None:
    path = str(tmp_path / "scope.db")
    store = TraceStore(path)
    assert store.schema_version == len(MIGRATIONS)
    store.close()

    # Reopening does not re-apply migrations (executescript would fail on
    # CREATE TABLE without IF NOT EXISTS if it ran twice).
    store = TraceStore(path)
    assert store.schema_version == len(MIGRATIONS)
    store.close()


def test_wal_mode_on_file_databases(tmp_path) -> None:
    path = str(tmp_path / "scope.db")
    store = TraceStore(path)
    rows = store.query("PRAGMA journal_mode")
    assert rows[0][0] == "wal"
    store.close()


def test_expected_indexes_exist(store: TraceStore) -> None:
    rows = store.query("SELECT name FROM sqlite_master WHERE type = 'index'")
    names = {r["name"] for r in rows}
    assert {
        "idx_spans_trace",
        "idx_spans_time",
        "idx_spans_model_time",
        "idx_spans_kind_time",
        "idx_spans_status",
    } <= names


def test_hot_attributes_become_columns(store: TraceStore) -> None:
    trace = make_llm_trace("t", start=10.0, latency_ms=100)
    llm = trace.spans[1]
    llm.attributes["custom_tag"] = "checkout-v2"  # stays in the JSON blob
    store.insert_traces([trace])

    row = store.query(
        "SELECT model, input_tokens, cost_usd, attributes FROM spans WHERE kind = 'llm'"
    )[0]
    assert row["model"] == "claude-sonnet-4-5"
    assert row["input_tokens"] == 100
    assert row["cost_usd"] == 0.001
    assert "custom_tag" in row["attributes"]
    assert "model" not in row["attributes"]  # extracted, not duplicated

    spans = store.list_spans(kind="llm")
    assert spans[0]["attributes"] == {"custom_tag": "checkout-v2"}


def test_reingest_same_trace_is_idempotent(store: TraceStore) -> None:
    trace = make_llm_trace("dup", start=10.0, latency_ms=100)
    store.insert_traces([trace])
    store.insert_traces([trace])
    assert len(store.list_spans(trace_id="dup", limit=100)) == 2


def test_annotations_persist_with_spans(store: TraceStore) -> None:
    trace = make_llm_trace("ann", start=10.0, latency_ms=100)
    trace.spans[1].annotate("pii", "warning", "email detected (1 match(es))")
    store.insert_traces([trace])
    anns = store.list_annotations()
    assert len(anns) == 1
    assert anns[0]["check_name"] == "pii"
    assert anns[0]["span_name"] == "llm.completion"


def test_annotation_foreign_key_enforced(store: TraceStore) -> None:
    try:
        store.add_annotation("nonexistent-span", "pii", "warning", "x")
        raised = False
    except sqlite3.IntegrityError:
        raised = True
    assert raised
