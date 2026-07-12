"""Dashboard routes return 200 with the expected chart markup."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from tests.conftest import make_llm_trace

from llmscope.collector import create_app
from llmscope.store import TraceStore


@pytest.fixture
def client(store: TraceStore) -> Iterator[TestClient]:
    traces = [
        make_llm_trace(
            f"t{i}",
            start=1000.0 + i * 600,
            latency_ms=100 + 50 * i,
            model="claude-sonnet-4-5" if i % 2 else "gpt-4o-mini",
            cost_usd=0.002 * (i + 1),
        )
        for i in range(6)
    ]
    traces.append(make_llm_trace("boom", start=5000.0, latency_ms=900, status="error"))
    store.insert_traces(traces)
    store.record_alert_event("high-p95-latency", "firing", 2400.0, 2000.0, "msg", 5200.0)
    with TestClient(create_app(store)) as c:
        yield c


def test_overview_renders_charts_and_tables(client: TestClient) -> None:
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text

    # No external assets: self-contained page.
    assert "http://" not in page.replace("http://testserver", "")
    assert "<script src" not in page and "<link" not in page

    # Charts are inline SVG.
    assert "data-chart='line'" in page  # latency percentile series
    assert "data-chart='bars'" in page  # cost by model
    assert "<polyline" in page and "<rect" in page

    # Stat cards and tables.
    assert "p95 latency (24h)" in page
    assert "error rate (24h)" in page
    assert "claude-sonnet-4-5" in page
    assert "high-p95-latency" in page  # alert event row
    assert "/dashboard/trace/t0" in page  # link to detail view


def test_overview_on_empty_store() -> None:
    store = TraceStore(":memory:")
    with TestClient(create_app(store)) as client:
        response = client.get("/dashboard")
    assert response.status_code == 200
    assert "No spans ingested yet" in response.text
    store.close()


def test_trace_detail_waterfall(client: TestClient) -> None:
    response = client.get("/dashboard/trace/t1")
    assert response.status_code == 200
    page = response.text
    assert "data-chart='waterfall-root'" in page
    assert "data-chart='waterfall'" in page  # span bars
    assert "[chain]" in page and "[llm]" in page
    assert "claude-sonnet-4-5" in page
    assert "quality findings" in page


def test_trace_detail_shows_error_span_and_findings(client: TestClient, store: TraceStore) -> None:
    store.add_annotation("boom-llm", "pii", "warning", "email detected (1 match(es))")
    page = client.get("/dashboard/trace/boom").text
    assert "#ff6369" in page  # error color on the waterfall bar
    assert "email detected" in page


def test_trace_detail_404(client: TestClient) -> None:
    assert client.get("/dashboard/trace/nope").status_code == 404


def test_html_is_escaped(store: TraceStore) -> None:
    trace = make_llm_trace(
        "xss",
        start=1000.0,
        latency_ms=100,
        prompt="<script>alert(1)</script>",
        name="<b>bold</b>",
    )
    store.insert_traces([trace])
    with TestClient(create_app(store)) as client:
        page = client.get("/dashboard/trace/xss").text
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
