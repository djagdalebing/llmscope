"""Span nesting, contextvars propagation (sync + async), decorator, clock."""

from __future__ import annotations

import asyncio

import pytest

from llmscope.sdk import InMemoryExporter
from llmscope.trace import Span, Trace, Tracer
from tests.conftest import FakeClock


def test_nested_spans_record_parentage(tracer: Tracer, exporter: InMemoryExporter) -> None:
    with tracer.trace("checkout-bot") as t:
        with tracer.span("retrieve", kind="retrieval") as retrieval:
            with tracer.span("model-call", kind="llm") as llm:
                pass
        with tracer.span("crm-update", kind="tool") as tool:
            pass

    assert len(exporter.traces) == 1
    trace = exporter.traces[0]
    assert trace is t
    root = trace.root_span
    assert root is not None and root.kind == "chain" and root.name == "checkout-bot"
    assert retrieval.parent_id == root.span_id
    assert llm.parent_id == retrieval.span_id
    assert tool.parent_id == root.span_id
    assert {s.trace_id for s in trace.spans} == {trace.trace_id}


def test_clock_injection_gives_exact_durations(tracer: Tracer, clock: FakeClock) -> None:
    with tracer.trace("timed"):
        with tracer.span("work", kind="tool") as span:
            clock.advance(1.5)
    assert span.start_time == 1000.0
    assert span.end_time == 1001.5
    assert span.duration_ms == pytest.approx(1500.0)


def test_exception_marks_span_and_root_as_error(tracer: Tracer, exporter: InMemoryExporter) -> None:
    with pytest.raises(ValueError, match="boom"):
        with tracer.trace("failing"):
            with tracer.span("inner", kind="llm"):
                raise ValueError("boom")

    trace = exporter.traces[0]  # exported despite the exception
    inner = next(s for s in trace.spans if s.name == "inner")
    root = trace.root_span
    assert inner.status == "error"
    assert inner.status_message == "ValueError: boom"
    assert root is not None and root.status == "error"
    assert all(s.end_time is not None for s in trace.spans)


def test_observe_decorator_sync(tracer: Tracer, exporter: InMemoryExporter) -> None:
    @tracer.observe(kind="tool", name="lookup")
    def lookup(x: int) -> int:
        return x * 2

    with tracer.trace("root"):
        assert lookup(21) == 42

    spans = exporter.traces[0].spans
    assert [s.name for s in spans] == ["root", "lookup"]
    assert spans[1].kind == "tool"


def test_observe_decorator_async_propagates_context(
    tracer: Tracer, exporter: InMemoryExporter
) -> None:
    @tracer.observe(kind="llm")
    async def call_model() -> str:
        current = tracer.current_span()
        assert current is not None and current.kind == "llm"
        return "ok"

    async def scenario() -> None:
        with tracer.trace("async-root"):
            await call_model()

    asyncio.run(scenario())
    trace = exporter.traces[0]
    llm = next(s for s in trace.spans if s.kind == "llm")
    root = trace.root_span
    assert root is not None
    assert llm.parent_id == root.span_id


def test_concurrent_tasks_get_isolated_span_contexts(
    tracer: Tracer, exporter: InMemoryExporter
) -> None:
    """Two concurrent tasks nest under the same root without cross-talk."""

    async def worker(name: str) -> None:
        with tracer.span(name, kind="tool") as span:
            await asyncio.sleep(0)
            # After awaiting, the current span must still be this task's span.
            assert tracer.current_span() is span

    async def scenario() -> None:
        with tracer.trace("fanout"):
            await asyncio.gather(worker("a"), worker("b"))
            assert tracer.current_span() is not None
            assert tracer.current_span().name == "fanout"  # type: ignore[union-attr]

    asyncio.run(scenario())
    trace = exporter.traces[0]
    root = trace.root_span
    assert root is not None
    children = trace.children_of(root.span_id)
    assert sorted(c.name for c in children) == ["a", "b"]
    assert all(c.parent_id == root.span_id for c in children)


def test_span_outside_trace_creates_implicit_trace(exporter: InMemoryExporter) -> None:
    tracer = Tracer(exporter=exporter)
    with tracer.span("orphan", kind="tool") as span:
        pass
    assert len(exporter.traces) == 1
    assert exporter.traces[0].metadata.get("implicit") is True
    assert span.trace_id == exporter.traces[0].trace_id


def test_invalid_span_kind_rejected() -> None:
    with pytest.raises(ValueError, match="unknown span kind"):
        Span(name="x", kind="database")


def test_trace_serialization_roundtrip(tracer: Tracer, exporter: InMemoryExporter) -> None:
    with tracer.trace("roundtrip", tenant="acme"):
        with tracer.span("llm-call", kind="llm", model="gpt-4o") as span:
            span.annotate("pii", "warning", "email detected")

    original = exporter.traces[0]
    restored = Trace.from_dict(original.to_dict())
    assert restored.trace_id == original.trace_id
    assert restored.metadata == {"tenant": "acme"}
    assert [s.span_id for s in restored.spans] == [s.span_id for s in original.spans]
    llm = next(s for s in restored.spans if s.kind == "llm")
    assert llm.attributes["model"] == "gpt-4o"
    assert llm.annotations[0].check == "pii"
    assert llm.annotations[0].severity == "warning"


def test_default_tracer_module_api(exporter: InMemoryExporter) -> None:
    import llmscope

    previous = llmscope.get_tracer().exporter
    try:
        llmscope.configure(exporter=exporter)
        with llmscope.trace("module-level"):
            with llmscope.span("inner", kind="retrieval"):
                assert llmscope.current_span() is not None
        assert len(exporter.traces) == 1
    finally:
        llmscope.configure(exporter=previous)
        llmscope.get_tracer().exporter = previous
