"""Client SDK: exporters, provider wrappers, and a deterministic MockProvider.

The SDK records each provider call as an ``llm`` span carrying the (optionally
redacted) prompt and completion, model id, token counts, latency, and computed
cost. Finished traces are handed to an exporter:

* :class:`InMemoryExporter` — keeps traces in a list (tests, offline demos).
* :class:`HTTPExporter` — buffers traces and posts batches to the collector's
  ``POST /v1/traces`` endpoint from a background thread. Batch size and flush
  interval are injectable; ``flush()`` is synchronous for deterministic tests.
"""

from __future__ import annotations

import atexit
import logging
import queue
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from llmscope.costs import compute_cost
from llmscope.trace import Trace, Tracer, get_tracer

logger = logging.getLogger("llmscope.sdk")

RedactFn = Callable[[str], str]


class InMemoryExporter:
    """Collects exported traces in memory. Thread-safe."""

    def __init__(self) -> None:
        self.traces: list[Trace] = []
        self._lock = threading.Lock()

    def export(self, traces: list[Trace]) -> None:
        with self._lock:
            self.traces.extend(traces)

    def flush(self) -> None:  # symmetry with HTTPExporter
        return None

    def shutdown(self) -> None:
        return None


class HTTPExporter:
    """Buffered background exporter posting trace batches to the collector.

    Traces are queued by the tracer thread and drained by a daemon worker that
    posts whenever ``batch_size`` traces have accumulated or ``flush_interval``
    seconds have elapsed, whichever comes first. A custom ``httpx.Client`` may
    be injected (e.g. with a ``MockTransport``) for tests.
    """

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8000",
        batch_size: int = 32,
        flush_interval: float = 2.0,
        client: httpx.Client | None = None,
        max_queue: int = 10_000,
    ) -> None:
        self.url = endpoint.rstrip("/") + "/v1/traces"
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self._client = client or httpx.Client(timeout=10.0)
        self._queue: queue.Queue[Trace] = queue.Queue(maxsize=max_queue)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._worker = threading.Thread(target=self._run, name="llmscope-exporter", daemon=True)
        self._worker.start()
        atexit.register(self.shutdown)

    def export(self, traces: list[Trace]) -> None:
        for trace in traces:
            try:
                self._queue.put_nowait(trace)
            except queue.Full:
                logger.warning("exporter queue full; dropping trace %s", trace.trace_id)
        if self._queue.qsize() >= self.batch_size:
            self._wake.set()

    def _drain(self) -> list[Trace]:
        batch: list[Trace] = []
        while len(batch) < self.batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _post(self, batch: list[Trace]) -> None:
        if not batch:
            return
        payload = {"traces": [t.to_dict() for t in batch]}
        try:
            response = self._client.post(self.url, json=payload)
            if response.status_code >= 400:
                logger.warning(
                    "collector rejected batch: %s %s", response.status_code, response.text
                )
        except httpx.HTTPError as exc:
            logger.warning("failed to export %d traces: %s", len(batch), exc)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=self.flush_interval)
            self._wake.clear()
            self._idle.clear()
            while True:
                batch = self._drain()
                if not batch:
                    break
                self._post(batch)
            self._idle.set()

    def flush(self, timeout: float = 10.0) -> None:
        """Synchronously post everything currently queued."""
        while not self._queue.empty():
            self._post(self._drain())
        self._idle.wait(timeout=timeout)

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self.flush()
        self._stop.set()
        self._wake.set()
        self._worker.join(timeout=5.0)
        self._client.close()


@dataclass
class CompletionResult:
    """Provider-agnostic view of one completion call."""

    model: str
    prompt: str
    completion: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float
    stop_reason: str = "end_turn"
    raw: Any = None


class ProviderError(RuntimeError):
    """Raised by providers on simulated or real upstream failures."""


class VirtualClock:
    """A manually-advanced clock, injectable into :class:`Tracer`.

    Lets the demo generate hours of realistic traffic in milliseconds while
    keeping span timestamps and latencies meaningful.
    """

    def __init__(self, start: float = 1_752_300_000.0) -> None:
        self._now = start

    def time(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds

    def set(self, timestamp: float) -> None:
        self._now = timestamp

    __call__ = time


_LOREM = [
    "Based",
    "on",
    "the",
    "retrieved",
    "documents,",
    "the",
    "answer",
    "involves",
    "checking",
    "the",
    "order",
    "status,",
    "validating",
    "the",
    "payment",
    "method,",
    "and",
    "confirming",
    "shipping",
    "details.",
    "The",
    "system",
    "indicates",
    "everything",
    "is",
    "processing",
    "normally",
    "and",
    "no",
    "further",
    "action",
    "is",
    "needed",
    "at",
    "this",
    "time.",
    "For",
    "additional",
    "context,",
    "consult",
    "the",
    "linked",
    "knowledge-base",
    "article",
    "on",
    "returns.",
]

_REFUSAL = "I'm sorry, but I can't help with that request."
_PII_SNIPPETS = (
    "You can reach the customer at john.doe@example.com for follow-up.",
    "The account holder's phone number on file is 607-555-0142.",
    "Records show the SSN 123-45-6789 associated with this claim.",
)


class MockProvider:
    """Deterministic offline LLM provider.

    All randomness flows from a seeded :class:`random.Random`, so a given seed
    reproduces the exact same completions, token counts, latencies, and error
    pattern. If constructed with a :class:`VirtualClock`, each call advances it
    by the simulated latency instead of sleeping.
    """

    def __init__(
        self,
        seed: int = 0,
        model: str = "claude-sonnet-4-5",
        error_rate: float = 0.0,
        slow_rate: float = 0.0,
        pii_rate: float = 0.0,
        refusal_rate: float = 0.0,
        clock: VirtualClock | None = None,
        base_latency_s: float = 0.9,
        lexicon: tuple[str, ...] | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.model = model
        self.error_rate = error_rate
        self.slow_rate = slow_rate
        self.pii_rate = pii_rate
        self.refusal_rate = refusal_rate
        self.clock = clock
        self.base_latency_s = base_latency_s
        self.lexicon = list(lexicon) if lexicon is not None else list(_LOREM)

    def _completion_text(self, verbosity: float = 1.0) -> str:
        n_words = max(8, int(self.rng.gauss(60 * verbosity, 15)))
        words = [self.rng.choice(self.lexicon) for _ in range(n_words)]
        return " ".join(words).capitalize() + "."

    def complete(
        self, prompt: str, model: str | None = None, verbosity: float = 1.0
    ) -> CompletionResult:
        model = model or self.model
        latency = max(0.05, self.rng.gauss(self.base_latency_s, self.base_latency_s * 0.3))
        if self.rng.random() < self.slow_rate:
            latency *= self.rng.uniform(3.0, 6.0)

        if self.clock is not None:
            self.clock.advance(latency)

        if self.rng.random() < self.error_rate:
            raise ProviderError("upstream provider returned 529 (overloaded)")

        roll = self.rng.random()
        if roll < self.refusal_rate:
            completion = _REFUSAL
            stop_reason = "end_turn"
        elif roll < self.refusal_rate + self.pii_rate:
            completion = self._completion_text(verbosity) + " " + self.rng.choice(_PII_SNIPPETS)
            stop_reason = "end_turn"
        else:
            completion = self._completion_text(verbosity)
            stop_reason = "max_tokens" if self.rng.random() < 0.02 else "end_turn"

        input_tokens = max(1, round(len(prompt) / 4 * self.rng.uniform(0.9, 1.1)))
        output_tokens = max(1, round(len(completion) / 4 * self.rng.uniform(0.9, 1.1)))
        return CompletionResult(
            model=model,
            prompt=prompt,
            completion=completion,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=latency,
            stop_reason=stop_reason,
        )


@dataclass
class LLMScopeClient:
    """High-level SDK entry point: trace provider calls with full telemetry.

    ``redact`` (if given) is applied to the prompt and completion before they
    are recorded, so PII can be scrubbed at the edge.
    """

    tracer: Tracer = field(default_factory=get_tracer)
    redact: RedactFn | None = None
    route: str | None = None

    def complete(
        self,
        provider: Any,
        prompt: str,
        model: str | None = None,
        name: str = "llm.completion",
        route: str | None = None,
        **kwargs: Any,
    ) -> CompletionResult:
        """Call ``provider.complete`` inside an ``llm`` span, recording telemetry."""
        with self.tracer.span(name, kind="llm") as span:
            effective_route = route or self.route
            if effective_route:
                span.set_attribute("route", effective_route)
            try:
                result: CompletionResult = provider.complete(prompt, model=model, **kwargs)
            except Exception:
                span.set_attribute("model", model or getattr(provider, "model", "unknown"))
                span.set_attribute("prompt", self._redact(prompt))
                raise
            self._record(span, result)
            return result

    def _redact(self, text: str) -> str:
        return self.redact(text) if self.redact is not None else text

    def _record(self, span: Any, result: CompletionResult) -> None:
        span.set_attribute("model", result.model)
        span.set_attribute("prompt", self._redact(result.prompt))
        span.set_attribute("completion", self._redact(result.completion))
        span.set_attribute("input_tokens", result.input_tokens)
        span.set_attribute("output_tokens", result.output_tokens)
        span.set_attribute("latency_s", result.latency_s)
        span.set_attribute("stop_reason", result.stop_reason)
        cost = compute_cost(
            result.model,
            result.input_tokens,
            result.output_tokens,
            prompt=result.prompt,
            completion=result.completion,
        )
        if cost is not None:
            span.set_attribute("cost_usd", round(cost.total_usd, 8))
            span.set_attribute("cost_estimated", cost.estimated)


def instrument_anthropic(client: Any, scope: LLMScopeClient | None = None) -> Any:
    """Wrap an ``anthropic.Anthropic`` client so ``messages.create`` is traced.

    Import-guarded: raises ``ImportError`` with guidance if the ``anthropic``
    package is not installed.
    """
    try:
        import anthropic  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the package
        raise ImportError(
            "instrument_anthropic requires the 'anthropic' package: pip install anthropic"
        ) from exc
    scope = scope or LLMScopeClient()
    original = client.messages.create

    def traced_create(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])
        prompt = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
        start = scope.tracer.clock()
        with scope.tracer.span("anthropic.messages.create", kind="llm") as span:
            response = original(*args, **kwargs)
            usage = getattr(response, "usage", None)
            completion = "".join(
                getattr(block, "text", "") for block in getattr(response, "content", [])
            )
            scope._record(
                span,
                CompletionResult(
                    model=model,
                    prompt=prompt,
                    completion=completion,
                    input_tokens=getattr(usage, "input_tokens", None),
                    output_tokens=getattr(usage, "output_tokens", None),
                    latency_s=scope.tracer.clock() - start,
                    stop_reason=str(getattr(response, "stop_reason", "end_turn")),
                    raw=response,
                ),
            )
            return response

    client.messages.create = traced_create
    return client


def instrument_openai(client: Any, scope: LLMScopeClient | None = None) -> Any:
    """Wrap an ``openai.OpenAI`` client so ``chat.completions.create`` is traced.

    Import-guarded: raises ``ImportError`` with guidance if the ``openai``
    package is not installed.
    """
    try:
        import openai  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the package
        raise ImportError(
            "instrument_openai requires the 'openai' package: pip install openai"
        ) from exc
    scope = scope or LLMScopeClient()
    original = client.chat.completions.create

    def traced_create(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])
        prompt = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
        start = scope.tracer.clock()
        with scope.tracer.span("openai.chat.completions.create", kind="llm") as span:
            response = original(*args, **kwargs)
            usage = getattr(response, "usage", None)
            choices = getattr(response, "choices", [])
            completion = (
                str(getattr(getattr(choices[0], "message", None), "content", "")) if choices else ""
            )
            scope._record(
                span,
                CompletionResult(
                    model=model,
                    prompt=prompt,
                    completion=completion,
                    input_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                    latency_s=scope.tracer.clock() - start,
                    stop_reason=str(getattr(choices[0], "finish_reason", "stop"))
                    if choices
                    else "stop",
                    raw=response,
                ),
            )
            return response

    client.chat.completions.create = traced_create
    return client
