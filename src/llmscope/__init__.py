"""llmscope: LLM-ops observability built from scratch.

Public API::

    import llmscope

    with llmscope.trace("checkout-bot") as t:
        with llmscope.span("retrieve", kind="retrieval"):
            ...

    @llmscope.observe(kind="llm")
    def call_model(prompt: str) -> str: ...
"""

from llmscope.sdk import (
    HTTPExporter,
    InMemoryExporter,
    LLMScopeClient,
    MockProvider,
    VirtualClock,
    instrument_anthropic,
    instrument_openai,
)
from llmscope.trace import (
    Span,
    Trace,
    Tracer,
    configure,
    current_span,
    get_tracer,
    observe,
    span,
    trace,
)

__version__ = "0.1.0"

__all__ = [
    "HTTPExporter",
    "InMemoryExporter",
    "LLMScopeClient",
    "MockProvider",
    "Span",
    "Trace",
    "Tracer",
    "VirtualClock",
    "__version__",
    "configure",
    "current_span",
    "get_tracer",
    "instrument_anthropic",
    "instrument_openai",
    "observe",
    "span",
    "trace",
]
