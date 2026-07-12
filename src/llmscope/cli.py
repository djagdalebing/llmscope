"""llmscope command line interface.

Commands
--------
* ``llmscope demo`` — generate seeded, realistic offline traffic (nested
  traces, errors, slow bursts, PII, refusals, drift) into a SQLite database.
* ``llmscope report`` — print a terminal summary: latency percentiles, cost,
  errors, guardrail findings, drift, and alert events.
* ``llmscope serve`` — run the collector + dashboard with uvicorn.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections.abc import Sequence
from typing import Any

from llmscope import analytics, quality
from llmscope.alerts import AlertEngine, Rule
from llmscope.sdk import (
    InMemoryExporter,
    LLMScopeClient,
    MockProvider,
    ProviderError,
    VirtualClock,
)
from llmscope.store import TraceStore
from llmscope.trace import Tracer

ROUTES = ("checkout-bot", "support-bot", "search-summarizer")
MODELS = ("claude-sonnet-4-5", "claude-haiku-4-5", "gpt-4o-mini")

_PROMPTS = (
    "Where is my order #48213? It was supposed to arrive on Tuesday.",
    "Summarize the refund policy for enterprise customers.",
    "What payment methods do you accept for annual plans?",
    "The checkout page keeps rejecting my card, what should I do?",
    "Compare the pro and team tiers for a 40-person org.",
    "How do I rotate my API keys without downtime?",
)

_DRIFTED_LEXICON = (
    "regarding",
    "the",
    "escalation",
    "ticket",
    "priority",
    "queue",
    "backlog",
    "incident",
    "postmortem",
    "root",
    "cause",
    "remediation",
    "timeline",
    "stakeholder",
    "communication",
    "severity",
    "classification",
    "oncall",
    "rotation",
    "paging",
    "policy",
    "runbook",
    "mitigation",
    "deployment",
    "rollback",
)

DEMO_RULES = [
    Rule(name="high-p95-latency", metric="p95_latency_ms", window_s=1800, threshold=2000.0),
    Rule(name="elevated-error-rate", metric="error_rate", window_s=1800, threshold=0.05),
    Rule(name="hourly-cost-budget", metric="cost_usd", window_s=3600, threshold=0.015),
    Rule(name="response-drift", metric="drift_psi", window_s=86400, threshold=0.2),
]


def generate_demo_traffic(
    store: TraceStore, seed: int = 42, n_traces: int = 300, end_time: float | None = None
) -> dict[str, int]:
    """Generate ``n_traces`` seeded traces spanning the 24h before ``end_time``."""
    rng = random.Random(seed)
    end = end_time if end_time is not None else time.time()
    start = end - 24 * 3600

    clock = VirtualClock(start)
    id_rng = random.Random(seed + 1)
    exporter = InMemoryExporter()
    tracer = Tracer(
        exporter=exporter,
        clock=clock.time,
        id_factory=lambda: f"{id_rng.getrandbits(64):016x}",
    )
    client = LLMScopeClient(tracer=tracer)

    baseline = MockProvider(seed=seed, clock=clock, pii_rate=0.03, refusal_rate=0.02)
    drifted = MockProvider(
        seed=seed + 2,
        clock=clock,
        pii_rate=0.03,
        refusal_rate=0.02,
        lexicon=_DRIFTED_LEXICON,
        base_latency_s=1.1,
    )
    slow = MockProvider(seed=seed + 3, clock=clock, slow_rate=0.85, base_latency_s=1.3)
    flaky = MockProvider(seed=seed + 6, clock=clock, error_rate=0.7)

    errors = 0
    for i in range(n_traces):
        t_start = start + (i + rng.random()) * (24 * 3600 / n_traces)
        clock.set(t_start)
        route = rng.choice(ROUTES)
        model = rng.choice(MODELS)
        prompt = rng.choice(_PROMPTS)

        age_from_end = end - t_start
        if 3600 <= age_from_end < 5400:  # slow burst 90-60 minutes before the end
            provider: MockProvider = slow
        elif 1500 <= age_from_end < 2700:  # error burst 45-25 minutes before the end
            provider = flaky
        elif t_start > start + 12 * 3600 and route == "support-bot":
            provider = drifted  # second-half drift on one route
        else:
            provider = baseline

        verbosity = 1.8 if provider is drifted else 1.0
        try:
            with tracer.trace(route, channel="web"):
                with tracer.span("retrieve-context", kind="retrieval", top_k=4):
                    clock.advance(rng.uniform(0.02, 0.08))
                client.complete(provider, prompt, model=model, route=route, verbosity=verbosity)
                if rng.random() < 0.3:
                    with tracer.span("update-crm", kind="tool", system="crm"):
                        clock.advance(rng.uniform(0.01, 0.05))
        except ProviderError:
            errors += 1

    store.insert_traces(exporter.traces)
    findings = quality.scan_store(store)

    engine = AlertEngine(store=store, rules=DEMO_RULES, notifiers=[], clock=clock.time)
    checkpoints = [end - m * 60 for m in (120, 90, 75, 60, 45, 35, 25, 10, 0)]
    alert_events = 0
    for checkpoint in checkpoints:
        clock.set(checkpoint)
        alert_events += len(engine.evaluate())

    return {
        "traces": len(exporter.traces),
        "spans": sum(len(t.spans) for t in exporter.traces),
        "errors": errors,
        "guardrail_findings": findings,
        "alert_events": alert_events,
    }


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    cells = [[str(c) for c in row] for row in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)
    ]

    def line(row: Sequence[str]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True))

    sep = "  ".join("-" * w for w in widths)
    return "\n".join([line(list(headers)), sep, *(line(r) for r in cells)])


def run_report(store: TraceStore, out: Any = None) -> None:
    """Print the terminal observability report for everything in the store."""

    def emit(text: str = "") -> None:
        print(text, file=out if out is not None else sys.stdout)

    bounds = store.query("SELECT MIN(start_time) AS lo, MAX(start_time) AS hi FROM spans")
    if not bounds or bounds[0]["lo"] is None:
        emit("no spans in store — run `llmscope demo` first")
        return
    lo, hi = float(bounds[0]["lo"]), float(bounds[0]["hi"])

    emit("== llmscope report " + "=" * 41)
    emit(
        f"window: {time.strftime('%Y-%m-%d %H:%M', time.gmtime(lo))} .. "
        f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(hi))} UTC"
    )
    emit()

    stats = analytics.latency_stats(store)
    if stats is not None:
        emit("-- llm latency " + "-" * 45)
        emit(
            _table(
                ("calls", "p50 (ms)", "p95 (ms)", "p99 (ms)", "mean (ms)", "max (ms)"),
                [
                    (
                        stats.count,
                        f"{stats.p50_ms:.0f}",
                        f"{stats.p95_ms:.0f}",
                        f"{stats.p99_ms:.0f}",
                        f"{stats.mean_ms:.0f}",
                        f"{stats.max_ms:.0f}",
                    )
                ],
            )
        )
        emit()

    emit("-- cost by model " + "-" * 43)
    cost_rows = analytics.cost_by_model(store)
    emit(
        _table(
            ("model", "calls", "input tok", "output tok", "cost (USD)"),
            [
                (
                    r["model"],
                    r["calls"],
                    r["input_tokens"],
                    r["output_tokens"],
                    f"${r['cost_usd']:.4f}",
                )
                for r in cost_rows
            ],
        )
    )
    emit(f"total spend: ${analytics.total_cost(store):.4f}")
    emit()

    rate, error_count, total = analytics.error_rate(store)
    emit("-- errors " + "-" * 50)
    emit(f"llm error rate: {rate * 100:.2f}%  ({error_count} of {total} calls)")
    emit()

    emit("-- guardrail findings " + "-" * 38)
    counts: dict[str, int] = {}
    for ann in store.list_annotations(limit=100_000):
        counts[ann["check_name"]] = counts.get(ann["check_name"], 0) + 1
    if counts:
        emit(_table(("check", "findings"), sorted(counts.items(), key=lambda kv: -kv[1])))
    else:
        emit("none")
    emit()

    mid = (lo + hi) / 2
    drift = quality.drift_report(store, lo, mid, mid, hi + 1)
    if drift is not None:
        emit("-- drift (first half vs second half) " + "-" * 23)
        emit(
            _table(
                ("length PSI", "vocab PSI", "embedding dist", "baseline n", "current n"),
                [
                    (
                        f"{drift.length_psi:.4f}",
                        f"{drift.vocabulary_psi:.4f}",
                        f"{drift.embedding_distance:.4f}",
                        drift.baseline_count,
                        drift.current_count,
                    )
                ],
            )
        )
        emit(f"drifted: {'yes' if drift.drifted else 'no'}  (PSI > 0.25 = major shift)")
        emit()

    events = store.list_alert_events(limit=20)
    emit("-- alert events " + "-" * 44)
    if events:
        emit(
            _table(
                ("rule", "state", "value", "at (UTC)"),
                [
                    (
                        e["rule_name"],
                        e["state"],
                        "-" if e["value"] is None else f"{e['value']:.4f}",
                        time.strftime("%H:%M:%S", time.gmtime(e["occurred_at"])),
                    )
                    for e in reversed(events)
                ],
            )
        )
    else:
        emit("none")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmscope", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate seeded offline demo traffic")
    demo.add_argument("--db", default="llmscope.db")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--traces", type=int, default=300)

    report = sub.add_parser("report", help="print a summary report")
    report.add_argument("--db", default="llmscope.db")

    serve = sub.add_parser("serve", help="run the collector and dashboard")
    serve.add_argument("--db", default="llmscope.db")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "demo":
        store = TraceStore(args.db)
        summary = generate_demo_traffic(store, seed=args.seed, n_traces=args.traces)
        print(f"wrote {summary['traces']} traces / {summary['spans']} spans to {args.db}")
        print(f"  provider errors simulated: {summary['errors']}")
        print(f"  guardrail findings:        {summary['guardrail_findings']}")
        print(f"  alert events:              {summary['alert_events']}")
        store.close()
        return 0

    if args.command == "report":
        store = TraceStore(args.db)
        run_report(store)
        store.close()
        return 0

    if args.command == "serve":  # pragma: no cover - thin uvicorn wrapper
        import uvicorn

        from llmscope.collector import create_app

        app = create_app(TraceStore(args.db))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1  # pragma: no cover - unreachable with required=True


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
