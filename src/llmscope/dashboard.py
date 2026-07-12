"""Self-contained HTML dashboard, server-side rendered by the collector.

Every chart is hand-rolled inline SVG — no external JavaScript, CSS, or font
dependencies, so the dashboard works fully offline. Views:

* ``/dashboard`` — latency percentile series, cost-by-model bars, error rate,
  recent traces table.
* ``/dashboard/trace/{trace_id}`` — span waterfall for one trace.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from typing import Any

from llmscope import analytics
from llmscope.store import TraceStore

_STYLE = """
:root { color-scheme: light dark; }
body { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
       margin: 0; background: #0f1117; color: #e6e8ee; }
header { padding: 16px 28px; border-bottom: 1px solid #2a2e3a; display: flex;
         align-items: baseline; gap: 14px; }
header h1 { font-size: 18px; margin: 0; letter-spacing: 0.5px; }
header .sub { color: #8b90a0; font-size: 13px; }
main { padding: 20px 28px; max-width: 1180px; margin: 0 auto; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
        gap: 18px; }
.card { background: #171a23; border: 1px solid #2a2e3a; border-radius: 10px;
        padding: 16px 18px; }
.card h2 { font-size: 13px; margin: 0 0 10px; color: #8b90a0; font-weight: 600;
           text-transform: uppercase; letter-spacing: 1px; }
.stat { font-size: 30px; font-weight: 700; }
.stat small { font-size: 13px; color: #8b90a0; font-weight: 400; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; color: #8b90a0; font-weight: 600; padding: 6px 8px;
     border-bottom: 1px solid #2a2e3a; }
td { padding: 6px 8px; border-bottom: 1px solid #21242f; }
tr:hover td { background: #1d2130; }
a { color: #7aa2ff; text-decoration: none; }
.ok { color: #4cc38a; } .error { color: #ff6369; }
svg text { fill: #8b90a0; font-size: 10px; }
.axis { stroke: #2a2e3a; stroke-width: 1; }
footer { color: #575c6b; font-size: 12px; padding: 18px 28px; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _fmt_ts(epoch: float | None) -> str:
    if epoch is None:
        return "-"
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def _page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{_esc(title)}</title><style>{_STYLE}</style></head><body>"
        "<header><h1>llmscope</h1>"
        f"<span class='sub'>{_esc(title)}</span>"
        "<span class='sub' style='margin-left:auto'><a href='/dashboard'>overview</a></span>"
        f"</header><main>{body}</main>"
        "<footer>rendered server-side &middot; zero external assets</footer>"
        "</body></html>"
    )


def _line_chart(
    series: list[dict[str, Any]],
    width: int = 520,
    height: int = 180,
    unit: str = "ms",
) -> str:
    """Render a time series as an SVG polyline with axis labels."""
    points = [
        (float(p["bucket_start"]), float(p["value"])) for p in series if p.get("value") is not None
    ]
    if not points:
        return "<p class='sub'>no data in window</p>"
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_max = max(ys) * 1.15 or 1.0
    pad_l, pad_b, pad_t = 46, 22, 8

    def sx(x: float) -> float:
        if x_max == x_min:
            return pad_l + (width - pad_l) / 2
        return pad_l + (x - x_min) / (x_max - x_min) * (width - pad_l - 8)

    def sy(y: float) -> float:
        return pad_t + (1 - y / y_max) * (height - pad_t - pad_b)

    coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in points)
    gridlines = []
    for frac in (0.0, 0.5, 1.0):
        y_val = y_max * frac
        gridlines.append(
            f"<line class='axis' x1='{pad_l}' y1='{sy(y_val):.1f}'"
            f" x2='{width - 8}' y2='{sy(y_val):.1f}'/>"
            f"<text x='2' y='{sy(y_val) + 3:.1f}'>{y_val:,.0f}{unit}</text>"
        )
    dots = "".join(
        f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='2' fill='#7aa2ff'/>" for x, y in points
    )
    return (
        f"<svg viewBox='0 0 {width} {height}' role='img' data-chart='line'>"
        + "".join(gridlines)
        + f"<polyline points='{coords}' fill='none' stroke='#7aa2ff' stroke-width='1.5'/>"
        + dots
        + f"<text x='{pad_l}' y='{height - 6}'>{_fmt_ts(x_min)}</text>"
        + f"<text x='{width - 130}' y='{height - 6}'>{_fmt_ts(x_max)}</text>"
        + "</svg>"
    )


def _bar_chart(
    rows: list[tuple[str, float]], width: int = 520, height: int = 40, unit: str = "$"
) -> str:
    """Horizontal bar chart: one row per (label, value)."""
    if not rows:
        return "<p class='sub'>no data in window</p>"
    total_height = height * len(rows)
    v_max = max(v for _, v in rows) or 1.0
    label_w, bar_max = 170, width - 260
    bars = []
    for i, (label, value) in enumerate(rows):
        y = i * height
        bar_w = max(1.0, value / v_max * bar_max)
        bars.append(
            f"<text x='0' y='{y + 22}'>{_esc(label[:26])}</text>"
            f"<rect x='{label_w}' y='{y + 10}' width='{bar_w:.1f}' height='16'"
            " rx='3' fill='#4cc38a' data-chart='bar'/>"
            f"<text x='{label_w + bar_w + 8:.1f}' y='{y + 22}'>{unit}{value:,.4f}</text>"
        )
    return (
        f"<svg viewBox='0 0 {width} {total_height}' role='img' data-chart='bars'>"
        + "".join(bars)
        + "</svg>"
    )


def render_dashboard(store: TraceStore, now: float | None = None) -> str:
    """Render the overview page over the trailing 24 hours of data."""
    rows = store.query("SELECT MAX(start_time) AS m FROM spans")
    latest = float(rows[0]["m"]) if rows and rows[0]["m"] is not None else 0.0
    end = now if now is not None else latest + 1.0
    start = end - 24 * 3600

    stats = analytics.latency_stats(store, since=start, until=end)
    rate, errors, total = analytics.error_rate(store, since=start, until=end)
    spend = analytics.total_cost(store, since=start, until=end)
    p95_series = analytics.time_series(
        store, start, end, bucket_s=(end - start) / 48, metric="p95_latency_ms"
    )
    costs = analytics.cost_by_model(store, since=start, until=end)
    traces = store.list_traces(limit=15)
    alert_events = store.list_alert_events(limit=8)

    stat_cards = (
        f"""
    <div class='grid'>
      <div class='card'><h2>p95 latency (24h)</h2>
        <div class='stat'>{stats.p95_ms:,.0f}<small> ms</small></div></div>
      <div class='card'><h2>llm calls (24h)</h2>
        <div class='stat'>{stats.count:,}</div></div>
      <div class='card'><h2>error rate (24h)</h2>
        <div class='stat'>{rate * 100:.2f}<small> % ({errors}/{total})</small></div></div>
      <div class='card'><h2>spend (24h)</h2>
        <div class='stat'>${spend:,.4f}</div></div>
    </div>
    """
        if stats
        else "<div class='card'><p>No spans ingested yet.</p></div>"
    )

    trace_rows = "".join(
        f"<tr><td><a href='/dashboard/trace/{_esc(t['trace_id'])}'>"
        f"{_esc(t['trace_id'][:12])}</a></td>"
        f"<td>{_esc(t['name'])}</td><td>{_fmt_ts(t['start_time'])}</td>"
        f"<td>{t['span_count']}</td>"
        f"<td class='{'error' if t['error_count'] else 'ok'}'>"
        f"{'error' if t['error_count'] else 'ok'}</td>"
        f"<td>${(t['cost_usd'] or 0):.5f}</td></tr>"
        for t in traces
    )
    alert_row_parts = []
    for e in alert_events:
        value_text = "" if e["value"] is None else f"{e['value']:.4f}"
        state_class = "error" if e["state"] == "firing" else "ok"
        alert_row_parts.append(
            f"<tr><td>{_esc(e['rule_name'])}</td>"
            f"<td class='{state_class}'>{_esc(e['state'])}</td>"
            f"<td>{value_text}</td>"
            f"<td>{_fmt_ts(e['occurred_at'])}</td></tr>"
        )
    alert_rows = "".join(alert_row_parts) or (
        "<tr><td colspan='4' class='sub'>no alert events</td></tr>"
    )

    body = f"""
    {stat_cards}
    <div class='grid' style='margin-top:18px'>
      <div class='card'><h2>p95 latency over time</h2>{_line_chart(p95_series)}</div>
      <div class='card'><h2>cost by model (24h)</h2>
        {_bar_chart([(c["model"], float(c["cost_usd"])) for c in costs])}</div>
    </div>
    <div class='grid' style='margin-top:18px'>
      <div class='card'><h2>recent traces</h2>
        <table><tr><th>trace</th><th>name</th><th>started</th><th>spans</th>
        <th>status</th><th>cost</th></tr>{trace_rows}</table></div>
      <div class='card'><h2>alert events</h2>
        <table><tr><th>rule</th><th>state</th><th>value</th><th>at</th></tr>
        {alert_rows}</table></div>
    </div>
    """
    return _page("overview", body)


_KIND_COLORS = {"chain": "#7aa2ff", "retrieval": "#e0b45c", "llm": "#4cc38a", "tool": "#c58fff"}


def render_trace_detail(store: TraceStore, trace_id: str) -> str | None:
    """Render one trace as a span waterfall; None if the trace is unknown."""
    trace = store.get_trace(trace_id)
    if trace is None:
        return None
    spans = trace["spans"]
    if not spans:
        return _page(f"trace {trace_id[:12]}", "<div class='card'><p>empty trace</p></div>")

    t0 = min(s["start_time"] for s in spans)
    t1 = max(s["end_time"] or s["start_time"] for s in spans)
    total = max(t1 - t0, 1e-9)
    width, row_h, label_w = 980, 26, 300

    bars = []
    for i, span in enumerate(spans):
        y = i * row_h
        x = label_w + (span["start_time"] - t0) / total * (width - label_w - 90)
        end = span["end_time"] or span["start_time"]
        w = max(2.0, (end - span["start_time"]) / total * (width - label_w - 90))
        color = "#ff6369" if span["status"] == "error" else _KIND_COLORS.get(span["kind"], "#888")
        depth = 0
        parent = span["parent_id"]
        by_id = {s["span_id"]: s for s in spans}
        while parent is not None and parent in by_id:
            depth += 1
            parent = by_id[parent]["parent_id"]
        dur = f"{span['duration_ms']:.0f}ms" if span["duration_ms"] is not None else "-"
        bars.append(
            f"<text x='{8 + depth * 14}' y='{y + 17}'>"
            f"{_esc(span['name'][:34])} <tspan fill='#575c6b'>[{_esc(span['kind'])}]</tspan></text>"
            f"<rect x='{x:.1f}' y='{y + 6}' width='{w:.1f}' height='14' rx='3'"
            f" fill='{color}' data-chart='waterfall'/>"
            f"<text x='{min(x + w + 6, width - 70):.1f}' y='{y + 17}'>{dur}</text>"
        )

    annotations = [(s["name"], a) for s in spans for a in s["annotations"]]
    ann_rows = (
        "".join(
            f"<tr><td>{_esc(name)}</td><td>{_esc(a['check_name'])}</td>"
            f"<td>{_esc(a['severity'])}</td><td>{_esc(a['detail'])}</td></tr>"
            for name, a in annotations
        )
        or "<tr><td colspan='4' class='sub'>no findings</td></tr>"
    )

    llm_spans = [s for s in spans if s["kind"] == "llm"]
    io_blocks = "".join(
        "<div class='card' style='margin-top:12px'>"
        f"<h2>{_esc(s['name'])} &middot; {_esc(s.get('model') or '')}</h2>"
        f"<p><b>prompt:</b> {_esc((s.get('prompt') or '')[:400])}</p>"
        f"<p><b>completion:</b> {_esc((s.get('completion') or '')[:400])}</p></div>"
        for s in llm_spans[:5]
    )

    body = f"""
    <div class='card'><h2>span waterfall &middot; {_esc(trace["name"])}
      &middot; {_fmt_ts(t0)}</h2>
      <svg viewBox='0 0 {width} {len(spans) * row_h}' role='img' data-chart='waterfall-root'>
        {"".join(bars)}
      </svg></div>
    <div class='card' style='margin-top:18px'><h2>quality findings</h2>
      <table><tr><th>span</th><th>check</th><th>severity</th><th>detail</th></tr>
      {ann_rows}</table></div>
    {io_blocks}
    """
    return _page(f"trace {trace_id[:12]}", body)
