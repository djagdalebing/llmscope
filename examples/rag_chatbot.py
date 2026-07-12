"""Instrumented mini-app: a fake RAG support chatbot, fully offline.

Demonstrates the instrumentation surface end to end:

* nested spans: chain > retrieval > llm > tool
* the ``@observe`` decorator and the ``span(...)`` context manager
* the redaction hook scrubbing PII before it is recorded
* traces landing in a collector (in-process here via TestClient; point
  ``HTTPExporter`` at ``llmscope serve`` for the real network path)

Run it::

    python examples/rag_chatbot.py
"""

from __future__ import annotations

import llmscope
from llmscope import LLMScopeClient, MockProvider
from llmscope.quality import redact
from llmscope.sdk import InMemoryExporter

KNOWLEDGE_BASE = {
    "refunds": "Refunds are processed within 5 business days of approval.",
    "shipping": "Standard shipping takes 3-5 business days; express is overnight.",
    "billing": "Billing runs on the first of each month; proration applies.",
}


@llmscope.observe(kind="retrieval", name="kb.search")
def search_knowledge_base(query: str) -> list[str]:
    """Toy retriever: keyword match over the knowledge base."""
    hits = [text for topic, text in KNOWLEDGE_BASE.items() if topic in query.lower()]
    span = llmscope.current_span()
    if span is not None:
        span.set_attribute("hits", len(hits))
    return hits or list(KNOWLEDGE_BASE.values())


@llmscope.observe(kind="tool", name="crm.log_interaction")
def log_to_crm(customer_id: str, summary: str) -> None:
    """Toy CRM writer."""
    span = llmscope.current_span()
    if span is not None:
        span.set_attribute("customer_id", customer_id)
        span.set_attribute("summary_chars", len(summary))


def answer(client: LLMScopeClient, provider: MockProvider, question: str) -> str:
    with llmscope.trace("support-chat", customer="cust_1042"):
        context = search_knowledge_base(question)
        prompt = "Context:\n" + "\n".join(context) + f"\n\nQuestion: {question}"
        result = client.complete(provider, prompt, name="answer.generate", route="support-chat")
        log_to_crm("cust_1042", result.completion[:80])
        return result.completion


def main() -> None:
    exporter = InMemoryExporter()
    llmscope.configure(exporter=exporter)
    client = LLMScopeClient(redact=redact)
    provider = MockProvider(seed=7)

    questions = [
        "What is your refunds policy? My email is jane@example.com",
        "How long does shipping take?",
        "When does billing happen each month?",
    ]
    for question in questions:
        reply = answer(client, provider, question)
        print(f"Q: {question}\nA: {reply[:100]}...\n")

    # Ship the traces to a collector. Here we use the in-process ASGI app so
    # the example runs with zero infrastructure; swap the transport for a real
    # network client against `llmscope serve` in production.
    from starlette.testclient import TestClient

    from llmscope.collector import create_app
    from llmscope.sdk import HTTPExporter
    from llmscope.store import TraceStore

    store = TraceStore(":memory:")
    app = create_app(store)
    http_exporter = HTTPExporter(
        endpoint="http://testserver",
        batch_size=10,
        client=TestClient(app),
    )
    http_exporter.export(exporter.traces)
    http_exporter.shutdown()

    stored = store.list_traces(limit=10)
    print(f"collector now holds {len(stored)} traces:")
    for trace in stored:
        print(
            f"  {trace['trace_id'][:12]}  {trace['name']}"
            f"  spans={trace['span_count']}  cost=${trace['cost_usd'] or 0:.6f}"
        )
    llm_spans = store.list_spans(kind="llm")
    sample = llm_spans[0]["prompt"] or ""
    print("\nredaction check — first stored prompt contains '[EMAIL]':", "[EMAIL]" in sample)
    store.close()


if __name__ == "__main__":
    main()
