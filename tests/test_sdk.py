"""Exporter batching/flush, MockProvider determinism, client recording, redaction."""

from __future__ import annotations

import json

import httpx
import pytest
from tests.conftest import make_llm_trace

from llmscope.quality import redact
from llmscope.sdk import (
    HTTPExporter,
    InMemoryExporter,
    LLMScopeClient,
    MockProvider,
    ProviderError,
    VirtualClock,
)
from llmscope.trace import Tracer


def _capture_client(received: list[dict]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return httpx.Response(200, json={"accepted_traces": 1, "accepted_spans": 1})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_http_exporter_batches_by_size() -> None:
    received: list[dict] = []
    exporter = HTTPExporter(
        endpoint="http://collector:8000",
        batch_size=3,
        flush_interval=60.0,  # too long to trigger on its own
        client=_capture_client(received),
    )
    traces = [make_llm_trace(f"t{i}", start=1000.0 + i, latency_ms=100) for i in range(7)]
    exporter.export(traces)
    exporter.flush()
    exporter.shutdown()

    total = sum(len(batch["traces"]) for batch in received)
    assert total == 7
    assert all(len(batch["traces"]) <= 3 for batch in received)
    assert len(received) >= 3  # 7 traces / batch_size 3 -> at least 3 posts
    ids = [t["trace_id"] for batch in received for t in batch["traces"]]
    assert ids == [f"t{i}" for i in range(7)]


def test_http_exporter_flush_interval_drains_without_full_batch() -> None:
    received: list[dict] = []
    exporter = HTTPExporter(
        endpoint="http://collector:8000",
        batch_size=100,  # never reached
        flush_interval=0.05,
        client=_capture_client(received),
    )
    exporter.export([make_llm_trace("solo", start=1000.0, latency_ms=50)])
    import time

    deadline = time.time() + 5.0
    while not received and time.time() < deadline:
        time.sleep(0.01)
    exporter.shutdown()
    assert sum(len(b["traces"]) for b in received) == 1


def test_http_exporter_survives_collector_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    exporter = HTTPExporter(
        endpoint="http://down:8000",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    exporter.export([make_llm_trace("t", start=0.0, latency_ms=1)])
    exporter.flush()  # must not raise
    exporter.shutdown()


def test_mock_provider_is_deterministic_per_seed() -> None:
    a = MockProvider(seed=123)
    b = MockProvider(seed=123)
    other = MockProvider(seed=124)
    r1 = [a.complete("hello world").completion for _ in range(5)]
    r2 = [b.complete("hello world").completion for _ in range(5)]
    r3 = [other.complete("hello world").completion for _ in range(5)]
    assert r1 == r2
    assert r1 != r3


def test_mock_provider_advances_virtual_clock() -> None:
    clock = VirtualClock(start=5000.0)
    provider = MockProvider(seed=1, clock=clock)
    result = provider.complete("hi")
    assert clock.time() == pytest.approx(5000.0 + result.latency_s)


def test_client_records_llm_telemetry(tracer: Tracer, exporter: InMemoryExporter) -> None:
    provider = MockProvider(seed=9, model="claude-haiku-4-5")
    client = LLMScopeClient(tracer=tracer)
    with tracer.trace("call"):
        result = client.complete(provider, "What is the shipping policy?", route="support")

    llm = next(s for s in exporter.traces[0].spans if s.kind == "llm")
    assert llm.attributes["model"] == "claude-haiku-4-5"
    assert llm.attributes["completion"] == result.completion
    assert llm.attributes["input_tokens"] == result.input_tokens
    assert llm.attributes["route"] == "support"
    # haiku pricing: $1/M input, $5/M output (see costs.PRICING)
    expected = result.input_tokens * 1.0 / 1e6 + result.output_tokens * 5.0 / 1e6
    assert llm.attributes["cost_usd"] == pytest.approx(expected, abs=1e-7)
    assert llm.attributes["cost_estimated"] is False


def test_client_marks_provider_error(tracer: Tracer, exporter: InMemoryExporter) -> None:
    provider = MockProvider(seed=2, error_rate=1.0)
    client = LLMScopeClient(tracer=tracer)
    with pytest.raises(ProviderError):
        with tracer.trace("failing"):
            client.complete(provider, "hello")
    llm = next(s for s in exporter.traces[0].spans if s.kind == "llm")
    assert llm.status == "error"
    assert "529" in (llm.status_message or "")


def test_redaction_hook_scrubs_recorded_text(tracer: Tracer, exporter: InMemoryExporter) -> None:
    class PIIProvider:
        def complete(self, prompt: str, model: str | None = None) -> object:
            from llmscope.sdk import CompletionResult

            return CompletionResult(
                model="gpt-4o",
                prompt=prompt,
                completion="Contact john.doe@example.com or 607-555-0142.",
                input_tokens=10,
                output_tokens=12,
                latency_s=0.5,
            )

    client = LLMScopeClient(tracer=tracer, redact=redact)
    with tracer.trace("redacted"):
        result = client.complete(PIIProvider(), "my ssn is 123-45-6789")

    llm = next(s for s in exporter.traces[0].spans if s.kind == "llm")
    assert "[SSN]" in llm.attributes["prompt"]
    assert "123-45-6789" not in llm.attributes["prompt"]
    assert "[EMAIL]" in llm.attributes["completion"]
    assert "[PHONE]" in llm.attributes["completion"]
    # The returned result is untouched; only the recorded telemetry is redacted.
    assert "john.doe@example.com" in result.completion


def test_instrument_helpers_are_import_guarded() -> None:
    import importlib.util

    from llmscope.sdk import instrument_anthropic, instrument_openai

    if importlib.util.find_spec("anthropic") is None:
        with pytest.raises(ImportError, match="pip install anthropic"):
            instrument_anthropic(object())
    if importlib.util.find_spec("openai") is None:
        with pytest.raises(ImportError, match="pip install openai"):
            instrument_openai(object())
