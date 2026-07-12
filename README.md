# llmscope

[![CI](https://github.com/djagdalebing/llmscope/actions/workflows/ci.yml/badge.svg)](https://github.com/djagdalebing/llmscope/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An LLM-ops observability platform built **from scratch** — no OpenTelemetry, no
Prometheus client, no vendor observability SDKs. llmscope implements the
primitives itself: a tracing SDK with contextvars propagation, a batching
exporter, a FastAPI collector backed by SQLite, percentile/cost analytics,
guardrail and drift monitoring, a declarative alerting engine, and a
zero-dependency server-rendered dashboard.

The point of the project is to show what actually sits inside tools like
Langfuse or LangSmith: how spans nest and propagate across async boundaries,
how token spend is accounted, what PSI drift math looks like, and how an alert
goes from threshold breach to firing to resolved.

Everything runs and tests fully offline. A deterministic, seeded
`MockProvider` generates realistic traffic — latencies, token counts, error
bursts, PII leaks, refusals, and vocabulary drift — so every feature has data
without an API key.

## Architecture

```mermaid
flowchart LR
    subgraph app [Instrumented app]
        SDK["SDK<br/>trace() / span() / @observe<br/>redaction hook, cost accounting"]
    end
    SDK -- "HTTPExporter<br/>batched POST /v1/traces" --> COL["Collector<br/>FastAPI ingest + query API"]
    COL --> DB[("SQLite<br/>WAL, migrations, indexes")]
    DB --> AN["Analytics<br/>p50/p95/p99, error rate,<br/>token + cost rollups"]
    DB --> QU["Quality<br/>guardrails, PSI drift,<br/>embedding-centroid drift"]
    DB --> AL["Alerts<br/>rules engine, dedup,<br/>log / webhook / file notifiers"]
    AN --> DASH["Dashboard<br/>SSR HTML + inline SVG<br/>zero external assets"]
    QU --> DASH
    AL --> DASH
```

## Trace data model

A **Trace** is a tree of **Spans**. Each span has:

| field | notes |
|---|---|
| `kind` | `llm`, `retrieval`, `tool`, or `chain` |
| `parent_id` | tree structure; the root span has `parent_id = null` |
| `start_time` / `end_time` | epoch seconds from an **injectable clock** (tests and demos use virtual time) |
| `status` | `ok` or `error` (+ `status_message` with the exception) |
| `attributes` | free-form dict; llm spans carry `model`, `prompt`, `completion`, `input_tokens`, `output_tokens`, `cost_usd`, `route` |
| `annotations` | guardrail findings (`check`, `severity`, `detail`) |

The current span is propagated with `contextvars`, so nesting is automatic in
sync and async code — spawned `asyncio` tasks inherit the context, and two
concurrent tasks nest under the same parent without cross-talk (tested).

```python
import llmscope
from llmscope import LLMScopeClient, MockProvider
from llmscope.quality import redact

client = LLMScopeClient(redact=redact)   # PII scrubbed before recording
provider = MockProvider(seed=7)          # or a wrapped real provider

@llmscope.observe(kind="retrieval")
def search(query: str) -> list[str]: ...

with llmscope.trace("checkout-bot"):
    context = search("refund policy")
    client.complete(provider, "Summarize: " + "\n".join(context), route="checkout")
```

Real providers are wrapped with `instrument_anthropic(client)` /
`instrument_openai(client)` (import-guarded; those packages are optional).
See [`examples/rag_chatbot.py`](examples/rag_chatbot.py) for a full
chain > retrieval > llm > tool trace landing in a collector.

## Quickstart

```bash
pip install -e .

llmscope demo     # seeded offline traffic: 300 traces into llmscope.db
llmscope report   # terminal summary
llmscope serve    # collector + dashboard on http://127.0.0.1:8000
```

Then open `http://127.0.0.1:8000/dashboard`: stat cards (p95 latency, call
volume, error rate, 24h spend), a p95 latency time series, a cost-by-model bar
chart, alert history, and a recent-traces table. Clicking a trace opens a span
waterfall with per-span timings, guardrail findings, and the recorded
prompt/completion pairs. The page is server-rendered HTML with hand-rolled
inline SVG — no external JS, CSS, or fonts, so it works with no network at all.

## Real output

Actual output of `llmscope demo && llmscope report` (seed 42, the default):

```
wrote 300 traces / 985 spans to llmscope.db
  provider errors simulated: 3
  guardrail findings:        19
  alert events:              9
```

```
== llmscope report =========================================
window: 2026-07-11 16:19 .. 2026-07-12 16:11 UTC

-- llm latency ---------------------------------------------
calls  p50 (ms)  p95 (ms)  p99 (ms)  mean (ms)  max (ms)
-----  --------  --------  --------  ---------  --------
300    929       1490      7153      1065       9345

-- cost by model -------------------------------------------
model              calls  input tok  output tok  cost (USD)
-----------------  -----  ---------  ----------  ----------
claude-sonnet-4-5  101    1358       12706       $0.1947
claude-haiku-4-5   99     1309       11579       $0.0592
gpt-4o-mini        100    1307       12400       $0.0076
total spend: $0.2615

-- errors --------------------------------------------------
llm error rate: 1.00%  (3 of 300 calls)

-- guardrail findings --------------------------------------
check               findings
------------------  --------
pii                 8
refusal             7
truncated_response  4

-- drift (first half vs second half) -----------------------
length PSI  vocab PSI  embedding dist  baseline n  current n
----------  ---------  --------------  ----------  ---------
0.6850      3.7566     0.0931          150         147
drifted: yes  (PSI > 0.25 = major shift)

-- alert events --------------------------------------------
rule                 state     value      at (UTC)
-------------------  --------  ---------  --------
response-drift       firing    0.5776     14:15:56
high-p95-latency     firing    8233.0599  15:00:56
elevated-error-rate  firing    0.2857     15:40:56
hourly-cost-budget   firing    0.0153     15:40:56
high-p95-latency     resolved  1080.9585  15:50:56
hourly-cost-budget   resolved  0.0143     15:50:56
hourly-cost-budget   firing    0.0158     16:05:56
elevated-error-rate  resolved  0.0000     16:15:56
hourly-cost-budget   resolved  0.0121     16:15:56
```

The demo timeline is engineered so every subsystem has something to show: a
slow burst 90-60 minutes before the end (p95 alert fires, then resolves), an
error burst 45-25 minutes out (error-rate alert), and one route switching to a
verbose incident-management vocabulary in the second half (drift alert).

## Quality monitoring

### Guardrails (per completion, at ingest)

* **PII detector** — regexes for emails, US phone numbers, SSNs.
* **Refusal detector** — phrase heuristics ("I'm sorry, but I can't...").
* **Empty/truncated detector** — empty output, `stop_reason == max_tokens`, or
  text ending mid-sentence.
* **Injection echo** — the completion repeats an injection phrase present in
  the prompt ("ignore previous instructions"), a signal the model obeyed
  hostile retrieved content.

Findings attach to spans as annotations and surface in the report, the query
API, and the trace waterfall view.

### Drift detection

Given a baseline window and a current window of completions:

1. **Response-length PSI.** Lengths are binned on baseline deciles, then

   `PSI = sum_i (p_i - q_i) * ln(p_i / q_i)`

   where `q_i` is the baseline proportion and `p_i` the current proportion in
   bin *i* (epsilon-smoothed so empty bins don't blow up). Interpretation
   follows the standard credit-scoring rule of thumb: < 0.1 stable, 0.1-0.25
   moderate shift, > 0.25 major shift. The test suite validates the
   implementation against a hand-computed two-bin example
   (`PSI([0.6,0.4] -> [0.4,0.6]) = 0.4 * ln(1.5) ~ 0.1622`).
2. **Vocabulary PSI** over token frequencies for the top-200 baseline
   vocabulary plus an "other" bucket — catches topic/style shifts that length
   alone misses.
3. **Embedding-centroid drift** with a from-scratch hashing embedder: each
   token is BLAKE2b-hashed to a bucket and a +/-1 sign, counts accumulate into
   a 256-dim vector, L2-normalized; drift is the cosine distance between
   window centroids. No vocabulary, no training, no model downloads.

## Alerting

Rules are declarative — metric, window, comparison, threshold:

```python
from llmscope.alerts import AlertEngine, Rule, WebhookNotifier

rules = [
    Rule(name="high-p95-latency",    metric="p95_latency_ms", window_s=600,  threshold=2000.0),
    Rule(name="hourly-cost-budget",  metric="cost_usd",       window_s=3600, threshold=5.0),
    Rule(name="elevated-error-rate", metric="error_rate",     window_s=600,  threshold=0.05),
    Rule(name="response-drift",      metric="drift_psi",      window_s=7200, threshold=0.2),
]
engine = AlertEngine(store=store, rules=rules,
                     notifiers=[WebhookNotifier("https://hooks.example/alerts")])
engine.run(interval_s=30)   # clock and sleep are injectable for tests
```

The engine tracks state per rule: a breach emits one `firing` event
(deduplicated while it stays breaching), and recovery emits one `resolved`
event. Notifiers: stdlib logging, webhook POST (tested against a real local
HTTP server), and a JSON-lines file sink. All transitions are persisted to the
`alert_events` table.

## Cost accounting

`costs.py` carries a pricing table (USD per 1M input/output tokens) for common
Anthropic and OpenAI models, last reviewed 2026-07 against the public pricing
pages. Dated model ids resolve by longest prefix
(`claude-sonnet-4-5-20250929` resolves to `claude-sonnet-4-5`, not
`claude-sonnet-4`). When a provider doesn't report usage, tokens are estimated
at ~4 characters/token — the long-standing BPE rule of thumb — and the cost is
flagged `estimated` so measured and estimated spend are never silently mixed.
Unknown models yield no cost rather than a guess.

## API surface

| endpoint | purpose |
|---|---|
| `POST /v1/traces` | batch ingest (validated; guardrails run on llm spans) |
| `GET /v1/traces` | trace summaries — time range, name, status, pagination |
| `GET /v1/traces/{id}` | one trace with all spans + annotations |
| `GET /v1/spans` | span search — kind, model, status, route, min latency, window |
| `GET /v1/analytics/latency` \| `/cost` \| `/errors` | rollups |
| `GET /dashboard`, `/dashboard/trace/{id}` | SSR dashboard |
| `GET /healthz` | liveness (used by the container HEALTHCHECK) |

Storage is SQLite in WAL mode with code-managed migrations (`PRAGMA
user_version` against an ordered migration list) and indexes on the hot query
paths (`trace_id`, `start_time`, `(model, start_time)`, `(kind, start_time)`,
`status`). Hot llm attributes are denormalized into columns so analytics run
as plain SQL.

## CI/CD

This repo doubles as a CI/CD showcase. Four workflows:

* **[ci.yml](.github/workflows/ci.yml)** — on push/PR: `ruff check` +
  `ruff format --check`, `mypy`, then a 3.11/3.12 test matrix with pip
  caching, `pytest --cov` gated at **85% coverage** (config in
  `pyproject.toml`), and a coverage table written to `$GITHUB_STEP_SUMMARY`.
* **[docker.yml](.github/workflows/docker.yml)** — on push to `main`: buildx
  build with GitHub Actions layer cache (`type=gha`), pushed to
  `ghcr.io/djagdalebing/llmscope` tagged `latest` + commit SHA, authenticated
  with the workflow `GITHUB_TOKEN` (`packages: write`).
* **[release.yml](.github/workflows/release.yml)** — on `v*` tags: full test
  run, changelog generated from conventional commits by
  [`scripts/changelog.py`](scripts/changelog.py) (itself unit-tested,
  including against a real temporary git repo), and a GitHub Release via
  `softprops/action-gh-release`.
* **[security.yml](.github/workflows/security.yml)** — `pip-audit` on
  push/PR plus a weekly schedule.

Supporting pieces: multi-stage `Dockerfile` (wheel built in a builder stage,
non-root runtime user, `HEALTHCHECK` against `/healthz`), `docker-compose.yml`
with a persistent volume, `Makefile`, `.pre-commit-config.yaml`, and
Dependabot for pip, GitHub Actions, and Docker base images.

```bash
docker build -t llmscope .
docker run -p 8000:8000 llmscope
curl http://127.0.0.1:8000/healthz   # {"status":"ok","schema_version":3}
```

## Design decisions

* **Injectable clocks everywhere.** The tracer, alert engine, and demo all
  take a clock callable. The demo generates 24 hours of traffic in about two
  seconds of wall time using a `VirtualClock` that the mock provider advances
  by each call's simulated latency — timestamps and latencies stay meaningful,
  and alert-lifecycle tests are exact rather than sleep-based.
* **Percentiles verified against an oracle.** The linear-interpolation
  percentile is implemented by hand and tested against `numpy.percentile`
  across sizes 1-1000 and quantiles 0-100, plus hand-computed cases.
* **Redaction happens in the SDK, not the collector.** The `redact` hook runs
  before telemetry leaves the process, so raw PII never crosses the wire; the
  collector's PII guardrail is the second line of defense.
* **SQLite over a server database.** Single-file deploys, WAL for concurrent
  reader/writer, honest indexes. The store is one class behind which a
  Postgres implementation could sit.
* **Exporter drops rather than blocks.** Under backpressure (full queue) the
  HTTP exporter logs and drops traces — observability must never take down
  the app it observes.
* **Determinism as a feature.** Same seed produces an identical demo database
  (asserted in tests), which makes the README numbers reproducible:
  `llmscope demo` with defaults regenerates them (wall-clock timestamps
  aside).

## What this is not

An honest comparison with Langfuse / LangSmith:

* **No multi-tenant auth, orgs, or RBAC** — there is no auth at all; run it
  inside a trusted network.
* **No prompt management, eval datasets, or human annotation queues** — this
  is telemetry, not an eval platform.
* **No horizontal scale** — one SQLite file, one collector process. Fine for
  a team's staging traffic; not for millions of spans per hour.
* **Heuristic quality checks** — regex PII and phrase-based refusal detection
  have known false-negative classes; production systems layer ML classifiers
  on top.
* **No streaming/token-level telemetry** — spans record whole completions.

What it does have: the core loop — instrument, collect, store, analyze,
alert, visualize — implemented end to end, tested against oracles and
hand-computed values, and small enough to read in an afternoon.

## Development

```bash
make install    # deps + editable install
make lint       # ruff check + format check
make typecheck  # mypy
make coverage   # pytest with the 85% gate
make demo report serve
```

## License

MIT — see [LICENSE](LICENSE).
