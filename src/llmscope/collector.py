"""FastAPI collector: batch trace ingest, query APIs, analytics, dashboard.

Endpoints
---------
* ``POST /v1/traces`` — batch ingest with validation.
* ``GET /v1/traces`` — trace summaries with time/name/status filters.
* ``GET /v1/traces/{trace_id}`` — one trace with all spans.
* ``GET /v1/spans`` — span search (kind, model, status, min latency, window).
* ``GET /v1/analytics/latency`` / ``/cost`` / ``/errors`` — rollups.
* ``GET /dashboard`` and ``GET /dashboard/trace/{id}`` — SSR dashboard.
* ``GET /healthz`` — liveness probe for the container HEALTHCHECK.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from llmscope import analytics, dashboard, quality
from llmscope.store import TraceStore
from llmscope.trace import SPAN_KINDS, Trace


class AnnotationIn(BaseModel):
    check: str
    severity: Literal["info", "warning", "critical"] = "info"
    detail: str = ""


class SpanIn(BaseModel):
    span_id: str = Field(min_length=1, max_length=64)
    trace_id: str = Field(min_length=1, max_length=64)
    parent_id: str | None = None
    name: str = Field(min_length=1, max_length=512)
    kind: str
    start_time: float
    end_time: float | None = None
    status: Literal["ok", "error"] = "ok"
    status_message: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    annotations: list[AnnotationIn] = Field(default_factory=list)

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, value: str) -> str:
        if value not in SPAN_KINDS:
            raise ValueError(f"kind must be one of {SPAN_KINDS}")
        return value

    @field_validator("end_time")
    @classmethod
    def _validate_end(cls, value: float | None, info: Any) -> float | None:
        start = info.data.get("start_time")
        if value is not None and start is not None and value < start:
            raise ValueError("end_time must be >= start_time")
        return value


class TraceIn(BaseModel):
    trace_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)
    spans: list[SpanIn] = Field(min_length=1)


class IngestRequest(BaseModel):
    traces: list[TraceIn] = Field(min_length=1, max_length=1000)


class IngestResponse(BaseModel):
    accepted_traces: int
    accepted_spans: int


def create_app(store: TraceStore, run_guardrails: bool = True) -> FastAPI:
    """Build the collector app around a :class:`TraceStore`."""
    app = FastAPI(title="llmscope collector", version="0.1.0")
    app.state.store = store

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "schema_version": store.schema_version}

    @app.post("/v1/traces", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        traces = [Trace.from_dict(t.model_dump()) for t in request.traces]
        if run_guardrails:
            for trace in traces:
                for span in trace.spans:
                    if span.kind == "llm" and not span.annotations:
                        quality.annotate_span(span)
        span_count = store.insert_traces(traces)
        return IngestResponse(accepted_traces=len(traces), accepted_spans=span_count)

    @app.get("/v1/traces")
    def list_traces(
        since: float | None = None,
        until: float | None = None,
        name: str | None = None,
        status: Literal["ok", "error"] | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        traces = store.list_traces(
            since=since, until=until, name=name, status=status, limit=limit, offset=offset
        )
        return {"traces": traces, "limit": limit, "offset": offset}

    @app.get("/v1/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"trace {trace_id} not found")
        return trace

    @app.get("/v1/spans")
    def list_spans(
        kind: str | None = None,
        model: str | None = None,
        status: Literal["ok", "error"] | None = None,
        route: str | None = None,
        since: float | None = None,
        until: float | None = None,
        min_latency_ms: float | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        if kind is not None and kind not in SPAN_KINDS:
            raise HTTPException(status_code=422, detail=f"kind must be one of {SPAN_KINDS}")
        spans = store.list_spans(
            kind=kind,
            model=model,
            status=status,
            route=route,
            since=since,
            until=until,
            min_latency_ms=min_latency_ms,
            limit=limit,
            offset=offset,
        )
        return {"spans": spans, "limit": limit, "offset": offset}

    @app.get("/v1/analytics/latency")
    def latency(
        since: float | None = None,
        until: float | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        stats = analytics.latency_stats(store, since=since, until=until, model=model)
        if stats is None:
            return {"count": 0}
        return {
            "count": stats.count,
            "p50_ms": stats.p50_ms,
            "p95_ms": stats.p95_ms,
            "p99_ms": stats.p99_ms,
            "mean_ms": stats.mean_ms,
            "max_ms": stats.max_ms,
        }

    @app.get("/v1/analytics/cost")
    def cost(
        since: float | None = None,
        until: float | None = None,
        group_by: Literal["model", "day", "route"] = "model",
    ) -> dict[str, Any]:
        return {
            "group_by": group_by,
            "total_usd": analytics.total_cost(store, since=since, until=until),
            "buckets": analytics.cost_rollup(store, group_by=group_by, since=since, until=until),
        }

    @app.get("/v1/analytics/errors")
    def errors(since: float | None = None, until: float | None = None) -> dict[str, Any]:
        rate, error_count, total = analytics.error_rate(store, since=since, until=until)
        return {"error_rate": rate, "errors": error_count, "total": total}

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard_view() -> HTMLResponse:
        return HTMLResponse(dashboard.render_dashboard(store))

    @app.get("/dashboard/trace/{trace_id}", response_class=HTMLResponse)
    def dashboard_trace(trace_id: str) -> HTMLResponse:
        page = dashboard.render_trace_detail(store, trace_id)
        if page is None:
            raise HTTPException(status_code=404, detail=f"trace {trace_id} not found")
        return HTMLResponse(page)

    return app
