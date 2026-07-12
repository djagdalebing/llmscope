"""Analytics over the trace store: percentiles, error rates, cost rollups.

The percentile implementation is written from scratch using the same
"linear interpolation between closest ranks" definition as
``numpy.percentile(..., method="linear")``: for sorted values ``x_0..x_{n-1}``
the q-th percentile sits at fractional rank ``h = (n - 1) * q / 100`` and is
``x_floor(h) + (h - floor(h)) * (x_floor(h)+1 - x_floor(h))``. Tests verify it
against ``numpy.percentile`` as an oracle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from llmscope.store import TraceStore


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (numpy's default method), from scratch."""
    if not values:
        raise ValueError("percentile() of empty sequence")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    h = (len(ordered) - 1) * (q / 100.0)
    lo = math.floor(h)
    hi = min(lo + 1, len(ordered) - 1)
    frac = h - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


@dataclass(frozen=True)
class LatencyStats:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    max_ms: float


def _llm_latencies(
    store: TraceStore,
    since: float | None,
    until: float | None,
    model: str | None = None,
    route: str | None = None,
) -> list[float]:
    clauses = ["kind = 'llm'", "duration_ms IS NOT NULL"]
    params: list[Any] = []
    for clause, value in (
        ("start_time >= ?", since),
        ("start_time < ?", until),
        ("model = ?", model),
        ("route = ?", route),
    ):
        if value is not None:
            clauses.append(clause)
            params.append(value)
    rows = store.query(
        f"SELECT duration_ms FROM spans WHERE {' AND '.join(clauses)}", tuple(params)
    )
    return [float(r["duration_ms"]) for r in rows]


def latency_stats(
    store: TraceStore,
    since: float | None = None,
    until: float | None = None,
    model: str | None = None,
    route: str | None = None,
) -> LatencyStats | None:
    """p50/p95/p99/mean/max latency of llm spans in the window, or None if empty."""
    latencies = _llm_latencies(store, since, until, model=model, route=route)
    if not latencies:
        return None
    return LatencyStats(
        count=len(latencies),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        mean_ms=sum(latencies) / len(latencies),
        max_ms=max(latencies),
    )


def error_rate(
    store: TraceStore,
    since: float | None = None,
    until: float | None = None,
    kind: str = "llm",
) -> tuple[float, int, int]:
    """Return (error_rate, errors, total) for spans of ``kind`` in the window."""
    clauses = ["kind = ?"]
    params: list[Any] = [kind]
    if since is not None:
        clauses.append("start_time >= ?")
        params.append(since)
    if until is not None:
        clauses.append("start_time < ?")
        params.append(until)
    rows = store.query(
        "SELECT COUNT(*) AS total,"
        " SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS errors"
        f" FROM spans WHERE {' AND '.join(clauses)}",
        tuple(params),
    )
    total = int(rows[0]["total"] or 0)
    errors = int(rows[0]["errors"] or 0)
    return (errors / total if total else 0.0, errors, total)


def cost_by_model(
    store: TraceStore, since: float | None = None, until: float | None = None
) -> list[dict[str, Any]]:
    """Token and cost rollup per model, sorted by cost descending."""
    clauses = ["kind = 'llm'", "model IS NOT NULL"]
    params: list[Any] = []
    if since is not None:
        clauses.append("start_time >= ?")
        params.append(since)
    if until is not None:
        clauses.append("start_time < ?")
        params.append(until)
    rows = store.query(
        "SELECT model, COUNT(*) AS calls,"
        " SUM(COALESCE(input_tokens, 0)) AS input_tokens,"
        " SUM(COALESCE(output_tokens, 0)) AS output_tokens,"
        " SUM(COALESCE(cost_usd, 0.0)) AS cost_usd"
        f" FROM spans WHERE {' AND '.join(clauses)}"
        " GROUP BY model ORDER BY cost_usd DESC",
        tuple(params),
    )
    return [dict(r) for r in rows]


def cost_rollup(
    store: TraceStore,
    group_by: str = "day",
    since: float | None = None,
    until: float | None = None,
) -> list[dict[str, Any]]:
    """Cost/token rollup grouped by ``day``, ``model``, or ``route``."""
    if group_by == "day":
        key = "date(start_time, 'unixepoch')"
    elif group_by == "model":
        key = "COALESCE(model, 'unknown')"
    elif group_by == "route":
        key = "COALESCE(route, 'unknown')"
    else:
        raise ValueError(f"unsupported group_by: {group_by!r}")
    clauses = ["kind = 'llm'"]
    params: list[Any] = []
    if since is not None:
        clauses.append("start_time >= ?")
        params.append(since)
    if until is not None:
        clauses.append("start_time < ?")
        params.append(until)
    rows = store.query(
        f"SELECT {key} AS bucket, COUNT(*) AS calls,"
        " SUM(COALESCE(input_tokens, 0)) AS input_tokens,"
        " SUM(COALESCE(output_tokens, 0)) AS output_tokens,"
        " SUM(COALESCE(cost_usd, 0.0)) AS cost_usd"
        f" FROM spans WHERE {' AND '.join(clauses)}"
        " GROUP BY bucket ORDER BY bucket",
        tuple(params),
    )
    return [dict(r) for r in rows]


def total_cost(store: TraceStore, since: float | None = None, until: float | None = None) -> float:
    """Total LLM spend (USD) in the window."""
    clauses = ["kind = 'llm'"]
    params: list[Any] = []
    if since is not None:
        clauses.append("start_time >= ?")
        params.append(since)
    if until is not None:
        clauses.append("start_time < ?")
        params.append(until)
    rows = store.query(
        f"SELECT SUM(COALESCE(cost_usd, 0.0)) AS c FROM spans WHERE {' AND '.join(clauses)}",
        tuple(params),
    )
    return float(rows[0]["c"] or 0.0)


def time_series(
    store: TraceStore,
    since: float,
    until: float,
    bucket_s: float = 300.0,
    metric: str = "p95_latency_ms",
) -> list[dict[str, Any]]:
    """Time-bucketed series over llm spans.

    Supported metrics: ``p50_latency_ms``, ``p95_latency_ms``, ``p99_latency_ms``,
    ``count``, ``error_rate``, ``cost_usd``.
    """
    rows = store.query(
        "SELECT start_time, duration_ms, status, COALESCE(cost_usd, 0.0) AS cost_usd"
        " FROM spans WHERE kind = 'llm' AND start_time >= ? AND start_time < ?"
        " ORDER BY start_time",
        (since, until),
    )
    n_buckets = max(1, math.ceil((until - since) / bucket_s))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_buckets)]
    for row in rows:
        idx = min(n_buckets - 1, int((float(row["start_time"]) - since) // bucket_s))
        buckets[idx].append(dict(row))

    series = []
    for idx, items in enumerate(buckets):
        point: dict[str, Any] = {"bucket_start": since + idx * bucket_s, "count": len(items)}
        if metric == "count":
            point["value"] = float(len(items))
        elif metric == "error_rate":
            errs = sum(1 for i in items if i["status"] == "error")
            point["value"] = errs / len(items) if items else 0.0
        elif metric == "cost_usd":
            point["value"] = sum(float(i["cost_usd"]) for i in items)
        elif metric in ("p50_latency_ms", "p95_latency_ms", "p99_latency_ms"):
            q = float(metric[1:3])
            lats = [float(i["duration_ms"]) for i in items if i["duration_ms"] is not None]
            point["value"] = percentile(lats, q) if lats else None
        else:
            raise ValueError(f"unsupported metric: {metric!r}")
        series.append(point)
    return series
