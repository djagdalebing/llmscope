"""Declarative alerting rules engine with firing/resolved lifecycle.

A :class:`Rule` names a metric, an evaluation window, a comparison, and a
threshold — e.g. "p95 latency > 2000 ms over 10 minutes". The engine
evaluates rules against the store on a schedule (clock and sleep are
injectable for tests), tracks state per rule, deduplicates notifications
while a rule stays firing, and emits a resolved notification when the
condition clears. Notifiers: stdlib logging, webhook POST, and a JSON-lines
file sink.
"""

from __future__ import annotations

import json
import logging
import operator
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from llmscope import analytics, quality
from llmscope.store import TraceStore

logger = logging.getLogger("llmscope.alerts")

COMPARATORS: dict[str, Callable[[float, float], bool]] = {
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
}

STATE_OK = "ok"
STATE_FIRING = "firing"


@dataclass(frozen=True)
class Rule:
    """One alert rule.

    metric:
        ``p50_latency_ms`` / ``p95_latency_ms`` / ``p99_latency_ms``,
        ``error_rate`` (0..1), ``cost_usd`` (spend inside the window),
        or ``drift_psi`` (length-PSI, first vs second half of the window).
    window_s:
        Lookback window in seconds, ending at evaluation time.
    comparison:
        One of ``gt``, ``ge``, ``lt``, ``le``.
    """

    name: str
    metric: str
    window_s: float
    threshold: float
    comparison: str = "gt"

    def __post_init__(self) -> None:
        if self.comparison not in COMPARATORS:
            raise ValueError(f"unknown comparison {self.comparison!r}")
        if self.window_s <= 0:
            raise ValueError("window_s must be positive")

    def describe(self) -> str:
        symbol = {"gt": ">", "ge": ">=", "lt": "<", "le": "<="}[self.comparison]
        return f"{self.metric} {symbol} {self.threshold:g} over {self.window_s:g}s"


@dataclass(frozen=True)
class AlertEvent:
    rule: Rule
    state: str  # "firing" | "resolved"
    value: float | None
    occurred_at: float

    @property
    def message(self) -> str:
        value = "n/a" if self.value is None else f"{self.value:.4f}"
        return f"[{self.state.upper()}] {self.rule.name}: {self.rule.describe()} (value={value})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule.name,
            "condition": self.rule.describe(),
            "state": self.state,
            "value": self.value,
            "occurred_at": self.occurred_at,
        }


class LogNotifier:
    def notify(self, event: AlertEvent) -> None:
        level = logging.WARNING if event.state == STATE_FIRING else logging.INFO
        logger.log(level, "%s", event.message)


class FileNotifier:
    """Appends alert events as JSON lines."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def notify(self, event: AlertEvent) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict()) + "\n")


class WebhookNotifier:
    """POSTs alert events as JSON to a webhook URL."""

    def __init__(self, url: str, client: httpx.Client | None = None) -> None:
        self.url = url
        self._client = client or httpx.Client(timeout=5.0)

    def notify(self, event: AlertEvent) -> None:
        try:
            response = self._client.post(self.url, json=event.to_dict())
            if response.status_code >= 400:
                logger.warning("webhook returned %s for %s", response.status_code, event.message)
        except httpx.HTTPError as exc:
            logger.warning("webhook delivery failed: %s", exc)


def compute_metric(store: TraceStore, metric: str, since: float, until: float) -> float | None:
    """Evaluate one named metric over [since, until); None when there is no data."""
    if metric in ("p50_latency_ms", "p95_latency_ms", "p99_latency_ms"):
        stats = analytics.latency_stats(store, since=since, until=until)
        if stats is None:
            return None
        return {
            "p50_latency_ms": stats.p50_ms,
            "p95_latency_ms": stats.p95_ms,
            "p99_latency_ms": stats.p99_ms,
        }[metric]
    if metric == "error_rate":
        rate, _errors, total = analytics.error_rate(store, since=since, until=until)
        return rate if total else None
    if metric == "cost_usd":
        return analytics.total_cost(store, since=since, until=until)
    if metric == "drift_psi":
        return quality.drift_metric(store, since, until)
    raise ValueError(f"unknown metric {metric!r}")


@dataclass
class AlertEngine:
    """Evaluates rules against the store and manages alert lifecycle."""

    store: TraceStore
    rules: list[Rule]
    notifiers: list[Any] = field(default_factory=lambda: [LogNotifier()])
    clock: Callable[[], float] = time.time
    _states: dict[str, str] = field(default_factory=dict)

    def state(self, rule_name: str) -> str:
        return self._states.get(rule_name, STATE_OK)

    def evaluate(self) -> list[AlertEvent]:
        """Evaluate every rule once. Returns only *transition* events.

        A rule that is already firing and still breaching produces no new
        event (deduplication); a firing rule whose condition clears produces
        a ``resolved`` event.
        """
        now = self.clock()
        events: list[AlertEvent] = []
        for rule in self.rules:
            value = compute_metric(self.store, rule.metric, now - rule.window_s, now)
            breaching = value is not None and COMPARATORS[rule.comparison](value, rule.threshold)
            previous = self.state(rule.name)

            if breaching and previous != STATE_FIRING:
                self._states[rule.name] = STATE_FIRING
                events.append(AlertEvent(rule=rule, state="firing", value=value, occurred_at=now))
            elif not breaching and previous == STATE_FIRING:
                self._states[rule.name] = STATE_OK
                events.append(AlertEvent(rule=rule, state="resolved", value=value, occurred_at=now))

        for event in events:
            self.store.record_alert_event(
                rule_name=event.rule.name,
                state=event.state,
                value=event.value,
                threshold=event.rule.threshold,
                message=event.message,
                occurred_at=event.occurred_at,
            )
            for notifier in self.notifiers:
                notifier.notify(event)
        return events

    def run(
        self,
        interval_s: float = 30.0,
        iterations: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Evaluate on a schedule. ``iterations=None`` loops forever."""
        count = 0
        while iterations is None or count < iterations:
            self.evaluate()
            count += 1
            if iterations is not None and count >= iterations:
                break
            sleep(interval_s)


DEFAULT_RULES = [
    Rule(name="high-p95-latency", metric="p95_latency_ms", window_s=600, threshold=2000.0),
    Rule(name="hourly-cost-budget", metric="cost_usd", window_s=3600, threshold=5.0),
    Rule(name="elevated-error-rate", metric="error_rate", window_s=600, threshold=0.05),
    Rule(name="response-drift", metric="drift_psi", window_s=7200, threshold=0.2),
]
