"""Tracing data model and instrumentation API, built from scratch.

A :class:`Trace` is a tree of :class:`Span` objects. Spans carry a kind
(``llm``, ``retrieval``, ``tool``, ``chain``), wall-clock start/end times from
an injectable clock, an ``ok``/``error`` status, and a free-form attributes
dict. The current span is propagated through :mod:`contextvars`, so nesting is
automatic in both sync and async code (each ``asyncio`` task inherits a copy
of the context at creation time).
"""

from __future__ import annotations

import functools
import inspect
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

SPAN_KINDS = ("llm", "retrieval", "tool", "chain")

STATUS_OK = "ok"
STATUS_ERROR = "error"

_current_span: ContextVar[Span | None] = ContextVar("llmscope_current_span", default=None)
_current_trace: ContextVar[Trace | None] = ContextVar("llmscope_current_trace", default=None)


def _default_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Annotation:
    """A finding attached to a span, e.g. by a guardrail check."""

    check: str
    severity: str  # "info" | "warning" | "critical"
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"check": self.check, "severity": self.severity, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Annotation:
        return cls(
            check=str(data["check"]),
            severity=str(data.get("severity", "info")),
            detail=str(data.get("detail", "")),
        )


@dataclass
class Span:
    """A single timed operation within a trace."""

    name: str
    kind: str = "chain"
    span_id: str = field(default_factory=_default_id)
    trace_id: str = ""
    parent_id: str | None = None
    start_time: float = 0.0
    end_time: float | None = None
    status: str = STATUS_OK
    status_message: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    annotations: list[Annotation] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in SPAN_KINDS:
            raise ValueError(f"unknown span kind {self.kind!r}; expected one of {SPAN_KINDS}")

    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000.0

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def annotate(self, check: str, severity: str, detail: str) -> None:
        self.annotations.append(Annotation(check=check, severity=severity, detail=detail))

    def record_error(self, exc: BaseException) -> None:
        self.status = STATUS_ERROR
        self.status_message = f"{type(exc).__name__}: {exc}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "status": self.status,
            "status_message": self.status_message,
            "attributes": self.attributes,
            "annotations": [a.to_dict() for a in self.annotations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Span:
        return cls(
            name=str(data["name"]),
            kind=str(data.get("kind", "chain")),
            span_id=str(data["span_id"]),
            trace_id=str(data.get("trace_id", "")),
            parent_id=data.get("parent_id"),
            start_time=float(data.get("start_time", 0.0)),
            end_time=None if data.get("end_time") is None else float(data["end_time"]),
            status=str(data.get("status", STATUS_OK)),
            status_message=data.get("status_message"),
            attributes=dict(data.get("attributes", {})),
            annotations=[Annotation.from_dict(a) for a in data.get("annotations", [])],
        )


@dataclass
class Trace:
    """A tree of spans rooted at one operation (e.g. one chat request)."""

    name: str
    trace_id: str = field(default_factory=_default_id)
    spans: list[Span] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def root_span(self) -> Span | None:
        for span in self.spans:
            if span.parent_id is None:
                return span
        return None

    @property
    def start_time(self) -> float | None:
        if not self.spans:
            return None
        return min(s.start_time for s in self.spans)

    @property
    def end_time(self) -> float | None:
        ends = [s.end_time for s in self.spans if s.end_time is not None]
        return max(ends) if ends else None

    def children_of(self, span_id: str | None) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "metadata": self.metadata,
            "spans": [s.to_dict() for s in self.spans],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trace:
        return cls(
            name=str(data["name"]),
            trace_id=str(data["trace_id"]),
            metadata=dict(data.get("metadata", {})),
            spans=[Span.from_dict(s) for s in data.get("spans", [])],
        )


class Tracer:
    """Creates traces and spans, propagating the current span via contextvars.

    Parameters
    ----------
    exporter:
        Object with an ``export(traces)`` method, called with a one-element
        list each time a root span finishes. ``None`` discards traces.
    clock:
        Callable returning the current time as epoch seconds. Injectable for
        deterministic tests and virtual-time demo traffic.
    id_factory:
        Callable returning unique hex ids. Injectable for reproducible demos.
    """

    def __init__(
        self,
        exporter: Any | None = None,
        clock: Callable[[], float] = time.time,
        id_factory: Callable[[], str] = _default_id,
    ) -> None:
        self.exporter = exporter
        self.clock = clock
        self.id_factory = id_factory

    def current_span(self) -> Span | None:
        return _current_span.get()

    def current_trace(self) -> Trace | None:
        return _current_trace.get()

    @contextmanager
    def trace(self, name: str, **metadata: Any) -> Iterator[Trace]:
        """Start a new trace with a root ``chain`` span."""
        trace = Trace(name=name, trace_id=self.id_factory(), metadata=metadata)
        trace_token = _current_trace.set(trace)
        try:
            with self.span(name, kind="chain"):
                yield trace
        finally:
            _current_trace.reset(trace_token)
            if self.exporter is not None:
                self.exporter.export([trace])

    @contextmanager
    def span(self, name: str, kind: str = "chain", **attributes: Any) -> Iterator[Span]:
        """Open a child span of the current span (or a root span if none)."""
        trace = _current_trace.get()
        if trace is None:
            # Spans outside an explicit trace get an implicit single-span trace.
            with self.trace(name) as implicit:
                implicit.metadata["implicit"] = True
                root = implicit.root_span
                assert root is not None
                root.kind = kind if root.kind == "chain" else root.kind
                root.attributes.update(attributes)
                yield root
            return

        parent = _current_span.get()
        span = Span(
            name=name,
            kind=kind,
            span_id=self.id_factory(),
            trace_id=trace.trace_id,
            parent_id=parent.span_id if parent is not None else None,
            start_time=self.clock(),
            attributes=dict(attributes),
        )
        trace.spans.append(span)
        token = _current_span.set(span)
        try:
            yield span
        except BaseException as exc:
            span.record_error(exc)
            raise
        finally:
            span.end_time = self.clock()
            _current_span.reset(token)

    def observe(
        self, kind: str = "chain", name: str | None = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that wraps a sync or async function in a span."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            span_name = name or func.__qualname__

            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    with self.span(span_name, kind=kind):
                        return await func(*args, **kwargs)

                return async_wrapper

            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                with self.span(span_name, kind=kind):
                    return func(*args, **kwargs)

            return wrapper

        return decorator


_default_tracer = Tracer()


def get_tracer() -> Tracer:
    return _default_tracer


def configure(
    exporter: Any | None = None,
    clock: Callable[[], float] | None = None,
    id_factory: Callable[[], str] | None = None,
) -> Tracer:
    """Configure the process-wide default tracer."""
    if exporter is not None:
        _default_tracer.exporter = exporter
    if clock is not None:
        _default_tracer.clock = clock
    if id_factory is not None:
        _default_tracer.id_factory = id_factory
    return _default_tracer


@contextmanager
def trace(name: str, **metadata: Any) -> Iterator[Trace]:
    with _default_tracer.trace(name, **metadata) as t:
        yield t


@contextmanager
def span(name: str, kind: str = "chain", **attributes: Any) -> Iterator[Span]:
    with _default_tracer.span(name, kind=kind, **attributes) as s:
        yield s


def observe(
    kind: str = "chain", name: str | None = None
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return _default_tracer.observe(kind=kind, name=name)


def current_span() -> Span | None:
    return _default_tracer.current_span()
