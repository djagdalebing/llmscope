"""Collector API: ingest validation, query filters, pagination, analytics routes."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from llmscope.collector import create_app
from llmscope.store import TraceStore
from tests.conftest import make_llm_trace


@pytest.fixture
def store() -> Iterator[TraceStore]:
    s = TraceStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def client(store: TraceStore) -> Iterator[TestClient]:
    with TestClient(create_app(store)) as c:
        yield c


def _payload(**overrides: object) -> dict:
    trace = make_llm_trace("t1", start=1000.0, latency_ms=250).to_dict()
    trace.update(overrides)
    return {"traces": [trace]}


def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["schema_version"] >= 3


def test_ingest_roundtrip(client: TestClient) -> None:
    response = client.post("/v1/traces", json=_payload())
    assert response.status_code == 200
    assert response.json() == {"accepted_traces": 1, "accepted_spans": 2}

    got = client.get("/v1/traces/t1")
    assert got.status_code == 200
    trace = got.json()
    assert trace["name"] == "test-trace"
    assert len(trace["spans"]) == 2
    llm = next(s for s in trace["spans"] if s["kind"] == "llm")
    assert llm["model"] == "claude-sonnet-4-5"
    assert llm["duration_ms"] == pytest.approx(250.0)


def test_ingest_runs_guardrails(client: TestClient) -> None:
    trace = make_llm_trace(
        "pii-trace",
        start=1000.0,
        latency_ms=100,
        completion="Sure — email john@example.com with your SSN 123-45-6789.",
    )
    client.post("/v1/traces", json={"traces": [trace.to_dict()]})
    spans = client.get("/v1/spans", params={"kind": "llm"}).json()["spans"]
    checks = {a["check_name"] for a in spans[0]["annotations"]}
    assert "pii" in checks


def test_ingest_validation_rejects_bad_kind(client: TestClient) -> None:
    payload = _payload()
    payload["traces"][0]["spans"][0]["kind"] = "database"
    response = client.post("/v1/traces", json=payload)
    assert response.status_code == 422
    assert "kind must be one of" in response.text


def test_ingest_validation_rejects_end_before_start(client: TestClient) -> None:
    payload = _payload()
    payload["traces"][0]["spans"][0]["end_time"] = 1.0  # start is 1000.0
    response = client.post("/v1/traces", json=payload)
    assert response.status_code == 422
    assert "end_time must be >= start_time" in response.text


def test_ingest_validation_rejects_empty_batches(client: TestClient) -> None:
    assert client.post("/v1/traces", json={"traces": []}).status_code == 422
    assert client.post("/v1/traces", json={}).status_code == 422
    payload = _payload(spans=[])
    assert client.post("/v1/traces", json=payload).status_code == 422


def test_trace_listing_filters(client: TestClient) -> None:
    batch = {
        "traces": [
            make_llm_trace("a", start=1000.0, latency_ms=100, name="checkout").to_dict(),
            make_llm_trace("b", start=2000.0, latency_ms=100, name="support").to_dict(),
            make_llm_trace(
                "c", start=3000.0, latency_ms=100, name="support", status="error"
            ).to_dict(),
        ]
    }
    assert client.post("/v1/traces", json=batch).status_code == 200

    everything = client.get("/v1/traces").json()["traces"]
    assert len(everything) == 3
    assert everything[0]["trace_id"] == "c"  # newest first

    named = client.get("/v1/traces", params={"name": "support"}).json()["traces"]
    assert {t["trace_id"] for t in named} == {"b", "c"}

    windowed = client.get("/v1/traces", params={"since": 1500.0, "until": 2500.0}).json()["traces"]
    assert [t["trace_id"] for t in windowed] == ["b"]

    errored = client.get("/v1/traces", params={"status": "error"}).json()["traces"]
    assert [t["trace_id"] for t in errored] == ["c"]
    assert errored[0]["error_count"] == 1


def test_trace_pagination(client: TestClient) -> None:
    batch = {
        "traces": [
            make_llm_trace(f"t{i:02d}", start=1000.0 + i, latency_ms=100).to_dict()
            for i in range(5)
        ]
    }
    client.post("/v1/traces", json=batch)
    page1 = client.get("/v1/traces", params={"limit": 2, "offset": 0}).json()["traces"]
    page2 = client.get("/v1/traces", params={"limit": 2, "offset": 2}).json()["traces"]
    page3 = client.get("/v1/traces", params={"limit": 2, "offset": 4}).json()["traces"]
    ids = [t["trace_id"] for t in page1 + page2 + page3]
    assert ids == ["t04", "t03", "t02", "t01", "t00"]
    assert client.get("/v1/traces", params={"limit": 0}).status_code == 422


def test_span_filters(client: TestClient) -> None:
    batch = {
        "traces": [
            make_llm_trace("fast", start=1000.0, latency_ms=100, model="gpt-4o-mini").to_dict(),
            make_llm_trace(
                "slow", start=2000.0, latency_ms=4000, model="claude-sonnet-4-5"
            ).to_dict(),
            make_llm_trace(
                "bad", start=3000.0, latency_ms=200, model="gpt-4o-mini", status="error"
            ).to_dict(),
        ]
    }
    client.post("/v1/traces", json=batch)

    llm = client.get("/v1/spans", params={"kind": "llm"}).json()["spans"]
    assert len(llm) == 3
    by_model = client.get("/v1/spans", params={"model": "gpt-4o-mini"}).json()["spans"]
    assert {s["trace_id"] for s in by_model} == {"fast", "bad"}
    slow = client.get("/v1/spans", params={"min_latency_ms": 1000, "kind": "llm"}).json()["spans"]
    assert [s["trace_id"] for s in slow] == ["slow"]
    errs = client.get("/v1/spans", params={"status": "error", "kind": "llm"}).json()["spans"]
    assert [s["trace_id"] for s in errs] == ["bad"]
    assert client.get("/v1/spans", params={"kind": "database"}).status_code == 422


def test_get_trace_404(client: TestClient) -> None:
    assert client.get("/v1/traces/missing").status_code == 404


def test_analytics_endpoints(client: TestClient) -> None:
    batch = {
        "traces": [
            make_llm_trace(
                f"t{i}", start=1000.0 + i, latency_ms=100 * (i + 1), cost_usd=0.01
            ).to_dict()
            for i in range(4)
        ]
    }
    client.post("/v1/traces", json=batch)

    latency = client.get("/v1/analytics/latency").json()
    assert latency["count"] == 4
    assert latency["p50_ms"] == pytest.approx(250.0)  # [100,200,300,400] -> 250

    cost = client.get("/v1/analytics/cost").json()
    assert cost["total_usd"] == pytest.approx(0.04)
    assert cost["buckets"][0]["bucket"] == "claude-sonnet-4-5"

    errors = client.get("/v1/analytics/errors").json()
    assert errors == {"error_rate": 0.0, "errors": 0, "total": 4}

    empty = client.get("/v1/analytics/latency", params={"model": "nope"}).json()
    assert empty == {"count": 0}
