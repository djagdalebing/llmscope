"""Alert rule evaluation with a fake clock: fires, dedups, resolves; notifiers."""

from __future__ import annotations

import http.server
import json
import threading

import httpx
import pytest
from tests.conftest import FakeClock, make_llm_trace

from llmscope.alerts import (
    AlertEngine,
    AlertEvent,
    FileNotifier,
    LogNotifier,
    Rule,
    WebhookNotifier,
    compute_metric,
)
from llmscope.store import TraceStore


class RecordingNotifier:
    def __init__(self) -> None:
        self.events: list[AlertEvent] = []

    def notify(self, event: AlertEvent) -> None:
        self.events.append(event)


def _seed_latency(store: TraceStore, start: float, latencies_ms: list[float]) -> None:
    traces = [
        make_llm_trace(f"lat{start}-{i}", start=start + i, latency_ms=latency)
        for i, latency in enumerate(latencies_ms)
    ]
    store.insert_traces(traces)


def test_rule_validation() -> None:
    with pytest.raises(ValueError, match="unknown comparison"):
        Rule(name="bad", metric="error_rate", window_s=60, threshold=0.1, comparison="between")
    with pytest.raises(ValueError, match="window_s must be positive"):
        Rule(name="bad", metric="error_rate", window_s=0, threshold=0.1)
    rule = Rule(name="ok", metric="p95_latency_ms", window_s=600, threshold=2000)
    assert rule.describe() == "p95_latency_ms > 2000 over 600s"


def test_compute_metric_variants(store: TraceStore) -> None:
    _seed_latency(store, 100.0, [100, 200, 300, 400])
    store.insert_traces(
        [
            make_llm_trace("err", start=105.5, latency_ms=100, status="error", cost_usd=0.02),
        ]
    )
    assert compute_metric(store, "p50_latency_ms", 0, 1000) == pytest.approx(200.0)
    assert compute_metric(store, "error_rate", 0, 1000) == pytest.approx(1 / 5)
    assert compute_metric(store, "cost_usd", 0, 1000) == pytest.approx(0.001 * 4 + 0.02)
    assert compute_metric(store, "p99_latency_ms", 5000, 6000) is None  # empty window
    assert compute_metric(store, "error_rate", 5000, 6000) is None
    with pytest.raises(ValueError, match="unknown metric"):
        compute_metric(store, "gpu_temp", 0, 1000)


def test_alert_fires_dedups_and_resolves(store: TraceStore) -> None:
    clock = FakeClock(start=0.0)
    notifier = RecordingNotifier()
    rule = Rule(name="hot-p95", metric="p95_latency_ms", window_s=100, threshold=1000.0)
    engine = AlertEngine(store=store, rules=[rule], notifiers=[notifier], clock=clock)

    # t=100: healthy traffic -> no events.
    _seed_latency(store, 10.0, [100, 150, 200])
    clock.set(100.0)
    assert engine.evaluate() == []
    assert engine.state("hot-p95") == "ok"

    # t=200: slow traffic in window [100, 200) -> fires once.
    _seed_latency(store, 110.0, [3000, 4000, 5000])
    clock.set(200.0)
    events = engine.evaluate()
    assert [e.state for e in events] == ["firing"]
    assert engine.state("hot-p95") == "firing"

    # t=210: still breaching -> deduplicated, no new event.
    clock.set(210.0)
    assert engine.evaluate() == []
    assert engine.state("hot-p95") == "firing"

    # t=400: window [300, 400) has healthy traffic -> resolves once.
    _seed_latency(store, 310.0, [100, 120, 130])
    clock.set(400.0)
    events = engine.evaluate()
    assert [e.state for e in events] == ["resolved"]
    assert engine.state("hot-p95") == "ok"

    # Full lifecycle recorded in the store and delivered to the notifier.
    assert [e.state for e in notifier.events] == ["firing", "resolved"]
    history = store.list_alert_events()
    assert [(e["rule_name"], e["state"]) for e in history] == [
        ("hot-p95", "resolved"),
        ("hot-p95", "firing"),
    ]


def test_no_data_means_no_fire(store: TraceStore) -> None:
    clock = FakeClock(start=1000.0)
    rule = Rule(name="err", metric="error_rate", window_s=60, threshold=0.05)
    engine = AlertEngine(store=store, rules=[rule], notifiers=[], clock=clock)
    assert engine.evaluate() == []  # empty store, metric is None


def test_lt_comparison(store: TraceStore) -> None:
    clock = FakeClock(start=100.0)
    _seed_latency(store, 50.0, [100, 100, 100])
    rule = Rule(
        name="too-fast", metric="p50_latency_ms", window_s=100, threshold=500.0, comparison="lt"
    )
    engine = AlertEngine(store=store, rules=[rule], notifiers=[], clock=clock)
    events = engine.evaluate()
    assert [e.state for e in events] == ["firing"]


def test_run_schedule_uses_injectable_sleep(store: TraceStore) -> None:
    clock = FakeClock(start=100.0)
    sleeps: list[float] = []
    engine = AlertEngine(store=store, rules=[], notifiers=[], clock=clock)
    engine.run(interval_s=15.0, iterations=3, sleep=lambda s: sleeps.append(s))
    assert sleeps == [15.0, 15.0]  # no sleep after the final iteration


def test_file_notifier_writes_json_lines(tmp_path, store: TraceStore) -> None:
    path = tmp_path / "alerts.jsonl"
    rule = Rule(name="r", metric="error_rate", window_s=60, threshold=0.05)
    notifier = FileNotifier(path)
    notifier.notify(AlertEvent(rule=rule, state="firing", value=0.2, occurred_at=123.0))
    notifier.notify(AlertEvent(rule=rule, state="resolved", value=0.0, occurred_at=456.0))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [entry["state"] for entry in lines] == ["firing", "resolved"]
    assert lines[0]["rule"] == "r"
    assert lines[0]["condition"] == "error_rate > 0.05 over 60s"


def test_log_notifier_levels(caplog: pytest.LogCaptureFixture) -> None:
    rule = Rule(name="r", metric="error_rate", window_s=60, threshold=0.05)
    with caplog.at_level("INFO", logger="llmscope.alerts"):
        LogNotifier().notify(AlertEvent(rule=rule, state="firing", value=0.2, occurred_at=1.0))
        LogNotifier().notify(AlertEvent(rule=rule, state="resolved", value=0.0, occurred_at=2.0))
    assert caplog.records[0].levelname == "WARNING"
    assert caplog.records[1].levelname == "INFO"
    assert "[FIRING] r" in caplog.records[0].message


def test_webhook_notifier_posts_to_local_server() -> None:
    """Deliver a webhook to a real local HTTP server."""
    received: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            received.append(json.loads(self.rfile.read(length)))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/hook"
        rule = Rule(name="r", metric="cost_usd", window_s=3600, threshold=5.0)
        WebhookNotifier(url).notify(
            AlertEvent(rule=rule, state="firing", value=7.5, occurred_at=99.0)
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert received == [
        {
            "rule": "r",
            "condition": "cost_usd > 5 over 3600s",
            "state": "firing",
            "value": 7.5,
            "occurred_at": 99.0,
        }
    ]


def test_webhook_notifier_tolerates_failure(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    notifier = WebhookNotifier(
        "http://down/hook", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    rule = Rule(name="r", metric="cost_usd", window_s=60, threshold=1.0)
    with caplog.at_level("WARNING", logger="llmscope.alerts"):
        notifier.notify(AlertEvent(rule=rule, state="firing", value=2.0, occurred_at=1.0))
    assert any("webhook delivery failed" in r.message for r in caplog.records)
