"""Minimal Starlette HTTP/SSE gateway and web UI for Deep Research Agent (T7.2 / T7.3)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from dra.api.export import export_markdown_to_pdf_bytes
from dra.config import Settings, get_settings
from dra.graph import build_graph
from dra.observability.feedback import submit_user_feedback
from dra.observability.tracing import build_trace_config
from dra.security.auth import AuthError, SlidingWindowRateLimiter, verify_credentials

UI_PATH = Path(__file__).resolve().parent / "ui.html"


def _serialize_sources(state: dict[str, Any]) -> list[dict[str, Any]]:
    ordered = sorted(
        (state.get("sources") or {}).values(),
        key=lambda s: (-s.reliability_score, s.source_id),
    )
    return [
        {
            "source_id": s.source_id,
            "title": s.title,
            "url": s.url,
            "domain": s.domain,
            "source_type": s.source_type,
            "published_date": s.published_date,
            "snippet": s.snippet,
            "reliability_score": s.reliability_score,
        }
        for s in ordered
    ]


def _serialize_budget(budget: Any) -> dict[str, Any] | None:
    if budget is None:
        return None
    return {
        "input_tokens": int(getattr(budget, "input_tokens", 0)),
        "output_tokens": int(getattr(budget, "output_tokens", 0)),
        "estimated_cost_usd": round(float(getattr(budget, "estimated_cost_usd", 0.0)), 6),
        "tool_calls": int(getattr(budget, "tool_calls", 0)),
        "web_searches_used": int(getattr(budget, "web_searches_used", 0)),
        "llm_calls": int(getattr(budget, "llm_calls", 0)),
    }


def _summarize_node_update(node_name: str, update: Any) -> dict[str, Any]:
    """Extract safe UI progress metadata from a LangGraph node update."""
    if not isinstance(update, dict):
        return {}
    info: dict[str, Any] = {}
    brief = update.get("brief")
    if brief is not None:
        info["brief"] = {
            "title": getattr(brief, "title", ""),
            "core_question": getattr(brief, "core_question", ""),
            "sub_questions": list(getattr(brief, "sub_questions", []) or []),
            "language": getattr(brief, "language", "en"),
        }
    plan = update.get("plan")
    if plan is not None:
        info["plan"] = {
            "rationale": getattr(plan, "rationale", ""),
            "requires_academic_search": bool(getattr(plan, "requires_academic_search", False)),
            "tasks": [
                {
                    "task_id": t.task_id,
                    "topic": t.topic,
                    "preferred_sources": t.preferred_sources,
                    "queries": list(t.queries),
                }
                for t in (getattr(plan, "tasks", []) or [])
            ],
        }
    sources = update.get("sources")
    if isinstance(sources, dict) and sources:
        info["sources"] = _serialize_sources({"sources": sources})
    findings = update.get("findings")
    if isinstance(findings, list) and findings:
        info["findings_added"] = len(findings)
    gaps = update.get("gaps")
    if isinstance(gaps, list):
        info["gaps"] = list(gaps)
    verification = update.get("verification")
    if verification is not None:
        items = list(getattr(verification, "items", []) or [])
        info["verification"] = {
            "supported_ratio": round(float(getattr(verification, "supported_ratio", 1.0)), 3),
            "needs_rewrite": bool(getattr(verification, "needs_rewrite", False)),
            "total_claims": len(items),
            "verified_claims": sum(1 for item in items if item.verdict == "supported"),
        }
    budget = update.get("budget")
    if budget is not None:
        info["budget"] = _serialize_budget(budget)
    if node_name == "clarify" and update.get("clarification") is not None:
        clar = update["clarification"]
        info["clarification"] = {
            "need_clarification": bool(getattr(clar, "need_clarification", False)),
            "question": getattr(clar, "question", ""),
        }
    return info


def _format_run_response(thread_id: str, run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    brief = state.get("brief")
    plan = state.get("plan")
    verification = state.get("verification")
    budget_data = _serialize_budget(state.get("budget"))
    extra: dict[str, Any] = {}
    if brief is not None:
        extra["brief"] = {
            "title": getattr(brief, "title", ""),
            "core_question": getattr(brief, "core_question", ""),
            "sub_questions": list(getattr(brief, "sub_questions", []) or []),
        }
    if plan is not None:
        extra["plan"] = {
            "rationale": getattr(plan, "rationale", ""),
            "tasks": [
                {
                    "task_id": t.task_id,
                    "topic": t.topic,
                    "preferred_sources": t.preferred_sources,
                    "queries": list(t.queries),
                }
                for t in (getattr(plan, "tasks", []) or [])
            ],
        }
    if verification is not None:
        items = list(getattr(verification, "items", []) or [])
        extra["verification"] = {
            "supported_ratio": round(float(getattr(verification, "supported_ratio", 1.0)), 3),
            "total_claims": len(items),
            "verified_claims": sum(1 for item in items if item.verdict == "supported"),
        }
    if budget_data is not None:
        extra["budget"] = budget_data

    if "__interrupt__" in state and state["__interrupt__"]:
        return {
            "status": "awaiting_plan_approval",
            "thread_id": thread_id,
            "run_id": run_id,
            "interrupt": state["__interrupt__"][0].value,
            **extra,
        }
    report = state.get("report")
    if report is not None:
        return {
            "status": "completed",
            "thread_id": thread_id,
            "run_id": run_id,
            "report_markdown": report.markdown,
            "sources": _serialize_sources(state),
            **extra,
        }
    clar = state.get("clarification")
    if clar and clar.need_clarification:
        return {
            "status": "clarification_needed",
            "thread_id": thread_id,
            "run_id": run_id,
            "question": clar.question,
            **extra,
        }
    last_text = str(state["messages"][-1].content) if state.get("messages") else ""
    return {
        "status": "completed",
        "thread_id": thread_id,
        "run_id": run_id,
        "report_markdown": last_text,
        "sources": _serialize_sources(state),
        **extra,
    }


def create_app(
    *,
    graph_instance: Any | None = None,
    settings_override: Settings | None = None,
) -> Starlette:
    """Create the ASGI Starlette application wrapping the DRA graph."""
    if settings_override is None:
        get_settings().export_to_environ()
    checkpointer = MemorySaver()
    dra_graph = graph_instance or build_graph(checkpointer=checkpointer)
    artifacts: dict[str, dict[str, Any]] = {}
    limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    def _authorize(request: Request) -> JSONResponse | None:
        cfg = settings_override or get_settings()
        try:
            ident = verify_credentials(
                request.headers.get("authorization"),
                settings=cfg,
                x_api_key=request.headers.get("x-api-key"),
            )
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=401)
        if not limiter.check(str(ident["identity"])):
            return JSONResponse({"error": "Rate limit exceeded"}, status_code=429)
        return None

    async def health(_request: Request) -> JSONResponse:
        cfg = settings_override or get_settings()
        return JSONResponse({"ok": True, "version": cfg.app_version})

    async def ui(_request: Request) -> HTMLResponse:
        return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))

    async def create_run(request: Request) -> JSONResponse:
        err = _authorize(request)
        if err is not None:
            return err
        body = await request.json()
        question = str(body.get("question", "")).strip()
        if not question:
            return JSONResponse({"error": "Missing 'question'"}, status_code=400)
        thread_id = str(body.get("thread_id") or uuid.uuid4())
        run_id = str(uuid.uuid4())
        cfg = build_trace_config(
            run_id=run_id,
            thread_id=thread_id,
            configurable=body.get("configurable") or {},
        )
        out = await dra_graph.ainvoke({"messages": [HumanMessage(content=question)]}, config=cfg)
        payload = _format_run_response(thread_id, run_id, out)
        artifacts[thread_id] = payload
        return JSONResponse(payload)

    async def stream_run(request: Request) -> Response:
        err = _authorize(request)
        if err is not None:
            return err
        thread_id = request.path_params["thread_id"]
        question = request.query_params.get("question", "").strip()
        if not question:
            return JSONResponse({"error": "Missing 'question' query param"}, status_code=400)
        require_plan = request.query_params.get("require_plan_approval", "false").lower() == "true"
        configurable: dict[str, Any] = {"require_plan_approval": require_plan}
        allow_clar = request.query_params.get("allow_clarification")
        if allow_clar is not None:
            configurable["allow_clarification"] = allow_clar.lower() == "true"
        depth = request.query_params.get("depth", "fast").lower()
        depth_presets: dict[str, dict[str, int]] = {
            "fast": {
                "max_parallel_researchers": 2,
                "max_supervisor_iterations": 1,
                "max_gap_loops": 0,
                "max_tool_calls_per_researcher": 4,
                "max_web_searches_per_run": 5,
            },
            "balanced": {
                "max_parallel_researchers": 3,
                "max_supervisor_iterations": 2,
                "max_gap_loops": 1,
                "max_tool_calls_per_researcher": 5,
                "max_web_searches_per_run": 10,
            },
            "deep": {
                "max_parallel_researchers": 4,
                "max_supervisor_iterations": 3,
                "max_gap_loops": 2,
                "max_tool_calls_per_researcher": 6,
                "max_web_searches_per_run": 18,
            },
        }
        if depth in depth_presets:
            configurable.update(depth_presets[depth])
        search_provider_param = request.query_params.get("search_provider", "").lower()
        if search_provider_param in ("tavily", "duckduckgo", "arxiv"):
            configurable["search_provider"] = search_provider_param

        run_id = str(uuid.uuid4())
        cfg = build_trace_config(
            run_id=run_id,
            thread_id=thread_id,
            configurable=configurable,
        )

        async def _events() -> AsyncIterator[str]:
            try:
                async for chunk in dra_graph.astream(
                    {"messages": [HumanMessage(content=question)]},
                    config=cfg,
                    stream_mode="updates",
                ):
                    for node_name, update in chunk.items():
                        event_data = {
                            "event": "phase",
                            "node": node_name,
                            **_summarize_node_update(node_name, update),
                        }
                        yield f"data: {json.dumps(event_data)}\n\n"
                snapshot = await dra_graph.aget_state(cfg)
                state_vals = dict(snapshot.values)
                if snapshot.tasks and snapshot.tasks[0].interrupts:
                    state_vals["__interrupt__"] = snapshot.tasks[0].interrupts
                payload = _format_run_response(thread_id, run_id, state_vals)
                artifacts[thread_id] = payload
                yield f"data: {json.dumps({'event': 'done', 'payload': payload})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'event': 'error', 'error': str(exc)})}\n\n"

        return StreamingResponse(_events(), media_type="text/event-stream")

    async def resume_run(request: Request) -> JSONResponse:
        err = _authorize(request)
        if err is not None:
            return err
        thread_id = request.path_params["thread_id"]
        body = await request.json()
        run_id = str(uuid.uuid4())
        cfg = build_trace_config(run_id=run_id, thread_id=thread_id)
        out = await dra_graph.ainvoke(Command(resume=body), config=cfg)
        payload = _format_run_response(thread_id, run_id, out)
        artifacts[thread_id] = payload
        return JSONResponse(payload)

    async def export_run(request: Request) -> Response:
        err = _authorize(request)
        if err is not None:
            return err
        thread_id = request.path_params["thread_id"]
        fmt = request.query_params.get("format", "md").lower()
        payload = artifacts.get(thread_id)
        if not payload or not payload.get("report_markdown"):
            return JSONResponse({"error": "Report not found for thread"}, status_code=404)
        md = str(payload["report_markdown"])
        if fmt == "pdf":
            pdf_bytes = export_markdown_to_pdf_bytes(md, title=f"Report {thread_id}")
            return Response(
                pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="report-{thread_id}.pdf"'},
            )
        return Response(
            md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="report-{thread_id}.md"'},
        )

    async def feedback(request: Request) -> JSONResponse:
        err = _authorize(request)
        if err is not None:
            return err
        body = await request.json()
        rec = submit_user_feedback(
            run_id=str(body.get("run_id", "")),
            score=int(body.get("score", 0)),
            comment=str(body.get("comment", "")),
            question=str(body.get("question", "")),
        )
        return JSONResponse(rec)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/", ui, methods=["GET"]),
        Route("/api/runs", create_run, methods=["POST"]),
        Route("/api/runs/{thread_id}/stream", stream_run, methods=["GET"]),
        Route("/api/runs/{thread_id}/resume", resume_run, methods=["POST"]),
        Route("/api/runs/{thread_id}/export", export_run, methods=["GET"]),
        Route("/api/feedback", feedback, methods=["POST"]),
    ]
    return Starlette(routes=routes)
