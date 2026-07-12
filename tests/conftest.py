from __future__ import annotations

import itertools
from collections.abc import Iterator

import pytest

from llmscope.sdk import InMemoryExporter
from llmscope.store import TraceStore
from llmscope.trace import Span, Trace, Tracer


class FakeClock:
    """Deterministic, manually-advanced clock for tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def set(self, timestamp: float) -> None:
        self.now = timestamp


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def exporter() -> InMemoryExporter:
    return InMemoryExporter()


@pytest.fixture
def tracer(clock: FakeClock, exporter: InMemoryExporter) -> Tracer:
    counter = itertools.count()
    return Tracer(exporter=exporter, clock=clock, id_factory=lambda: f"id{next(counter):04d}")


@pytest.fixture
def store() -> Iterator[TraceStore]:
    s = TraceStore(":memory:")
    yield s
    s.close()


def make_llm_trace(
    trace_id: str,
    start: float,
    latency_ms: float,
    model: str = "claude-sonnet-4-5",
    status: str = "ok",
    input_tokens: int = 100,
    output_tokens: int = 50,
    cost_usd: float = 0.001,
    route: str = "test-route",
    prompt: str = "What is the refund policy?",
    completion: str = "Refunds are processed within five business days.",
    name: str = "test-trace",
) -> Trace:
    """Build a one-llm-span trace with exact timings for analytics fixtures."""
    root = Span(
        name=name,
        kind="chain",
        span_id=f"{trace_id}-root",
        trace_id=trace_id,
        start_time=start,
        end_time=start + latency_ms / 1000 + 0.01,
    )
    llm = Span(
        name="llm.completion",
        kind="llm",
        span_id=f"{trace_id}-llm",
        trace_id=trace_id,
        parent_id=root.span_id,
        start_time=start,
        end_time=start + latency_ms / 1000,
        status=status,
        attributes={
            "model": model,
            "route": route,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "prompt": prompt,
            "completion": completion,
        },
    )
    return Trace(name=name, trace_id=trace_id, spans=[root, llm])
