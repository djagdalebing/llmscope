"""End to end: seeded demo traffic -> stored data -> report numbers agree."""

from __future__ import annotations

import re
from collections.abc import Iterator

import pytest

from llmscope import analytics, cli
from llmscope.store import TraceStore

END = 1_752_300_000.0  # fixed end time so the whole pipeline is deterministic


@pytest.fixture(scope="module")
def demo_store() -> Iterator[TraceStore]:
    store = TraceStore(":memory:")
    summary = cli.generate_demo_traffic(store, seed=42, n_traces=300, end_time=END)
    store.summary = summary  # type: ignore[attr-defined]
    yield store
    store.close()


def test_demo_summary_matches_store(demo_store: TraceStore) -> None:
    summary = demo_store.summary  # type: ignore[attr-defined]
    assert summary["traces"] == 300

    stored_traces = demo_store.query("SELECT COUNT(*) AS n FROM traces")[0]["n"]
    stored_spans = demo_store.query("SELECT COUNT(*) AS n FROM spans")[0]["n"]
    assert stored_traces == summary["traces"]
    assert stored_spans == summary["spans"]

    # Simulated provider errors surface as error llm spans, one per failed call.
    _, errors, total = analytics.error_rate(demo_store)
    assert errors == summary["errors"]
    assert total == 300  # every trace makes exactly one llm call
    assert errors > 0, "demo must include failed calls"

    stored_findings = demo_store.query("SELECT COUNT(*) AS n FROM annotations")[0]["n"]
    assert stored_findings == summary["guardrail_findings"]
    assert summary["guardrail_findings"] > 0

    stored_alerts = demo_store.query("SELECT COUNT(*) AS n FROM alert_events")[0]["n"]
    assert stored_alerts == summary["alert_events"]
    assert summary["alert_events"] > 0


def test_demo_is_deterministic() -> None:
    a = TraceStore(":memory:")
    b = TraceStore(":memory:")
    sa = cli.generate_demo_traffic(a, seed=42, n_traces=80, end_time=END)
    sb = cli.generate_demo_traffic(b, seed=42, n_traces=80, end_time=END)
    assert sa == sb
    assert analytics.total_cost(a) == pytest.approx(analytics.total_cost(b))
    ids_a = [r["span_id"] for r in a.query("SELECT span_id FROM spans ORDER BY span_id")]
    ids_b = [r["span_id"] for r in b.query("SELECT span_id FROM spans ORDER BY span_id")]
    assert ids_a == ids_b
    different = cli.generate_demo_traffic(TraceStore(":memory:"), seed=7, n_traces=80, end_time=END)
    assert different != sa
    a.close()
    b.close()


def test_demo_exercises_every_feature(demo_store: TraceStore) -> None:
    # Nested span kinds all present.
    kinds = {r["kind"] for r in demo_store.query("SELECT DISTINCT kind FROM spans")}
    assert kinds == {"chain", "retrieval", "llm", "tool"}
    # Multiple models and routes.
    models = {
        r["model"]
        for r in demo_store.query("SELECT DISTINCT model FROM spans WHERE model IS NOT NULL")
    }
    assert len(models) == 3
    # PII findings exist (some responses leak emails/SSNs by design).
    checks = {a["check_name"] for a in demo_store.list_annotations(limit=10_000)}
    assert "pii" in checks and "refusal" in checks
    # Drift between halves of the window (support-bot switches lexicon).
    lo = float(demo_store.query("SELECT MIN(start_time) AS v FROM spans")[0]["v"])
    hi = float(demo_store.query("SELECT MAX(start_time) AS v FROM spans")[0]["v"])
    from llmscope import quality

    report = quality.drift_report(demo_store, lo, (lo + hi) / 2, (lo + hi) / 2, hi + 1)
    assert report is not None and report.drifted
    # Alert lifecycle includes at least one firing and one resolution.
    states = [e["state"] for e in demo_store.list_alert_events()]
    assert "firing" in states and "resolved" in states


def test_report_numbers_match_analytics(
    demo_store: TraceStore, capsys: pytest.CaptureFixture
) -> None:
    cli.run_report(demo_store)
    out = capsys.readouterr().out

    stats = analytics.latency_stats(demo_store)
    assert stats is not None
    latency_line = re.search(
        r"^(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", out, re.MULTILINE
    )
    assert latency_line is not None, out
    calls, p50, p95, p99, _mean, mx = (int(g) for g in latency_line.groups())
    assert calls == stats.count
    assert p50 == round(stats.p50_ms)
    assert p95 == round(stats.p95_ms)
    assert p99 == round(stats.p99_ms)
    assert mx == round(stats.max_ms)

    total_line = re.search(r"total spend: \$(\d+\.\d+)", out)
    assert total_line is not None
    assert float(total_line.group(1)) == pytest.approx(analytics.total_cost(demo_store), abs=5e-5)

    rate, errors, total = analytics.error_rate(demo_store)
    assert f"({errors} of {total} calls)" in out
    assert f"{rate * 100:.2f}%" in out


def test_cli_main_demo_and_report(tmp_path, capsys: pytest.CaptureFixture) -> None:
    db = str(tmp_path / "demo.db")
    assert cli.main(["demo", "--db", db, "--seed", "5", "--traces", "40"]) == 0
    demo_out = capsys.readouterr().out
    assert re.search(r"wrote 40 traces / \d+ spans", demo_out)

    assert cli.main(["report", "--db", db]) == 0
    report_out = capsys.readouterr().out
    assert "llmscope report" in report_out
    assert "cost by model" in report_out

    # A report against an empty database explains itself.
    empty_db = str(tmp_path / "empty.db")
    assert cli.main(["report", "--db", empty_db]) == 0
    assert "no spans in store" in capsys.readouterr().out


def test_example_rag_chatbot_runs(capsys: pytest.CaptureFixture) -> None:
    import importlib.util
    from pathlib import Path

    example = Path(__file__).parent.parent / "examples" / "rag_chatbot.py"
    spec = importlib.util.spec_from_file_location("rag_chatbot", example)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    out = capsys.readouterr().out
    assert "collector now holds 3 traces" in out
    assert "redaction check — first stored prompt contains '[EMAIL]': True" in out
