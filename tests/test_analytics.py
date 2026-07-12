"""Percentile math vs numpy oracle; rollups against hand-built fixtures."""

from __future__ import annotations

import random

import numpy as np
import pytest
from tests.conftest import make_llm_trace

from llmscope import analytics
from llmscope.store import TraceStore


class TestPercentile:
    def test_matches_numpy_oracle_on_random_data(self) -> None:
        rng = random.Random(7)
        for size in (1, 2, 3, 10, 101, 1000):
            values = [rng.gauss(500, 150) for _ in range(size)]
            for q in (0, 1, 25, 50, 75, 90, 95, 99, 99.9, 100):
                ours = analytics.percentile(values, q)
                oracle = float(np.percentile(values, q))
                assert ours == pytest.approx(oracle, rel=1e-12), (size, q)

    def test_known_values(self) -> None:
        # [10, 20, 30, 40]: p50 -> h = 1.5 -> 20 + 0.5*(30-20) = 25
        assert analytics.percentile([40, 10, 30, 20], 50) == pytest.approx(25.0)
        # p75 -> h = 2.25 -> 30 + 0.25*10 = 32.5
        assert analytics.percentile([10, 20, 30, 40], 75) == pytest.approx(32.5)
        assert analytics.percentile([10, 20, 30, 40], 0) == 10
        assert analytics.percentile([10, 20, 30, 40], 100) == 40

    def test_edge_cases(self) -> None:
        assert analytics.percentile([42.0], 95) == 42.0
        with pytest.raises(ValueError, match="empty"):
            analytics.percentile([], 50)
        with pytest.raises(ValueError, match="q must be"):
            analytics.percentile([1.0], 101)


@pytest.fixture
def seeded_store(store: TraceStore) -> TraceStore:
    """10 llm spans with known latencies, models, costs, and one error."""
    latencies = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    models = ["claude-sonnet-4-5"] * 6 + ["gpt-4o-mini"] * 4
    traces = []
    for i, (latency, model) in enumerate(zip(latencies, models, strict=True)):
        traces.append(
            make_llm_trace(
                f"trace{i}",
                start=1000.0 + i * 3600,  # one per hour
                latency_ms=latency,
                model=model,
                status="error" if i == 9 else "ok",
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.01,
                route="checkout" if i % 2 == 0 else "support",
            )
        )
    store.insert_traces(traces)
    return store


def test_latency_stats_fixture(seeded_store: TraceStore) -> None:
    stats = analytics.latency_stats(seeded_store)
    assert stats is not None
    assert stats.count == 10
    # sorted latencies 100..1000; p50 -> h=4.5 -> 500 + 0.5*100 = 550
    assert stats.p50_ms == pytest.approx(550.0)
    # p95 -> h = 8.55 -> 900 + 0.55*100 = 955
    assert stats.p95_ms == pytest.approx(955.0)
    # p99 -> h = 8.91 -> 991
    assert stats.p99_ms == pytest.approx(991.0)
    assert stats.mean_ms == pytest.approx(550.0)
    assert stats.max_ms == pytest.approx(1000.0)


def test_latency_stats_filters(seeded_store: TraceStore) -> None:
    stats = analytics.latency_stats(seeded_store, model="gpt-4o-mini")
    assert stats is not None and stats.count == 4
    assert stats.max_ms == pytest.approx(1000.0)
    # time filter: first 5 spans only (starts 1000..+4h)
    stats = analytics.latency_stats(seeded_store, until=1000.0 + 5 * 3600)
    assert stats is not None and stats.count == 5
    assert analytics.latency_stats(seeded_store, model="nonexistent") is None


def test_error_rate_fixture(seeded_store: TraceStore) -> None:
    rate, errors, total = analytics.error_rate(seeded_store)
    assert (rate, errors, total) == (0.1, 1, 10)
    rate, errors, total = analytics.error_rate(seeded_store, until=1000.0 + 5 * 3600)
    assert (rate, errors, total) == (0.0, 0, 5)


def test_cost_by_model_fixture(seeded_store: TraceStore) -> None:
    rows = analytics.cost_by_model(seeded_store)
    by_model = {r["model"]: r for r in rows}
    assert by_model["claude-sonnet-4-5"]["calls"] == 6
    assert by_model["claude-sonnet-4-5"]["cost_usd"] == pytest.approx(0.06)
    assert by_model["claude-sonnet-4-5"]["input_tokens"] == 600
    assert by_model["gpt-4o-mini"]["output_tokens"] == 200
    assert analytics.total_cost(seeded_store) == pytest.approx(0.10)


def test_cost_rollup_by_route_and_day(seeded_store: TraceStore) -> None:
    by_route = {r["bucket"]: r for r in analytics.cost_rollup(seeded_store, group_by="route")}
    assert by_route["checkout"]["calls"] == 5
    assert by_route["support"]["calls"] == 5
    days = analytics.cost_rollup(seeded_store, group_by="day")
    assert sum(r["calls"] for r in days) == 10
    with pytest.raises(ValueError, match="unsupported group_by"):
        analytics.cost_rollup(seeded_store, group_by="hour")


def test_time_series_buckets(seeded_store: TraceStore) -> None:
    # 10 spans, one per hour starting at t=1000; bucket by hour -> 1 span each.
    since, until = 1000.0, 1000.0 + 10 * 3600
    series = analytics.time_series(seeded_store, since, until, bucket_s=3600, metric="count")
    assert len(series) == 10
    assert all(p["value"] == 1.0 for p in series)

    p95 = analytics.time_series(seeded_store, since, until, bucket_s=3600, metric="p95_latency_ms")
    # A single value per bucket means p95 == that latency.
    assert [p["value"] for p in p95] == pytest.approx(
        [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    )

    err = analytics.time_series(seeded_store, since, until, bucket_s=3600, metric="error_rate")
    assert err[-1]["value"] == 1.0 and err[0]["value"] == 0.0

    cost = analytics.time_series(seeded_store, since, until, bucket_s=7200, metric="cost_usd")
    assert len(cost) == 5
    assert sum(p["value"] for p in cost) == pytest.approx(0.10)

    with pytest.raises(ValueError, match="unsupported metric"):
        analytics.time_series(seeded_store, since, until, metric="tps")
