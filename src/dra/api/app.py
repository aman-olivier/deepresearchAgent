"""Minimal Starlette HTTP/SSE gateway and web UI for Deep Research Agent (T7.2 / T7.3)."""

from __future__ import annotations

import json
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp

from dra.api.export import export_markdown_to_pdf_bytes
from dra.config import Settings, get_settings
from dra.graph import build_graph
from dra.observability.feedback import submit_user_feedback
from dra.observability.tracing import build_trace_config
from dra.providers.knowledge_base import EnterpriseKnowledgeBase, is_overview_query, normalize_zone
from dra.security.auth import AuthError, SlidingWindowRateLimiter, verify_credentials

UI_PATH = Path(__file__).resolve().parent / "ui.html"
_SESSION_COOKIE = "dra_session"
_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline HTTP security headers to all responses."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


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
    knowledge_base: EnterpriseKnowledgeBase | None = None,
) -> Starlette:
    """Create the ASGI Starlette application wrapping the DRA graph."""
    if settings_override is None:
        get_settings().export_to_environ()
    initial_cfg = settings_override or get_settings()
    checkpointer = MemorySaver()
    kb = knowledge_base or EnterpriseKnowledgeBase(initial_cfg.knowledge_base_path)
    dra_graph = graph_instance or build_graph(checkpointer=checkpointer, private_retriever=kb)
    artifacts: dict[str, dict[str, Any]] = {}
    thread_owners: dict[str, str] = {}
    thread_configs: dict[str, dict[str, Any]] = {}
    sessions: dict[str, dict[str, Any]] = {}
    limiter = SlidingWindowRateLimiter(
        max_requests=initial_cfg.rate_limit_requests,
        window_seconds=initial_cfg.rate_limit_window_seconds,
    )

    def _resolve_identity(request: Request) -> dict[str, Any]:
        cfg = settings_override or get_settings()
        auth_header = request.headers.get("authorization")
        x_api_key = request.headers.get("x-api-key")
        if auth_header or x_api_key or not cfg.api_auth_enabled:
            return verify_credentials(auth_header, settings=cfg, x_api_key=x_api_key)

        sid = request.cookies.get(_SESSION_COOKIE)
        if sid and sid in sessions:
            sess = sessions[sid]
            if float(sess.get("expires_at", 0.0)) > time.time():
                return {
                    "identity": sess["identity"],
                    "permissions": list(sess.get("permissions", [])),
                }
            sessions.pop(sid, None)
        raise AuthError("Missing or invalid API credentials")

    def _authorize(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
        try:
            ident = _resolve_identity(request)
        except AuthError as exc:
            return None, JSONResponse({"error": str(exc)}, status_code=401)
        if not limiter.check(str(ident["identity"])):
            return None, JSONResponse({"error": "Rate limit exceeded"}, status_code=429)
        return ident, None

    def _validate_thread_id(thread_id: str) -> JSONResponse | None:
        if not _THREAD_ID_RE.fullmatch(thread_id):
            return JSONResponse({"error": "Invalid thread_id format"}, status_code=400)
        return None

    def _check_thread_access(
        thread_id: str,
        identity: str,
        *,
        claim_if_new: bool = False,
    ) -> JSONResponse | None:
        owner = thread_owners.get(thread_id)
        if owner is not None:
            if owner != identity:
                return JSONResponse(
                    {"error": "Forbidden: thread belongs to another identity"},
                    status_code=403,
                )
            return None
        if claim_if_new:
            thread_owners[thread_id] = identity
        return None

    def _validate_question(question: str, cfg: Settings) -> JSONResponse | None:
        if not question:
            return JSONResponse({"error": "Missing 'question'"}, status_code=400)
        if len(question) > cfg.max_question_chars:
            return JSONResponse(
                {"error": f"Question exceeds maximum length ({cfg.max_question_chars} chars)"},
                status_code=400,
            )
        return None

    async def health(_request: Request) -> JSONResponse:
        cfg = settings_override or get_settings()
        return JSONResponse({"ok": True, "version": cfg.app_version})

    async def auth_me(request: Request) -> JSONResponse:
        cfg = settings_override or get_settings()
        if not cfg.api_auth_enabled:
            return JSONResponse(
                {"auth_enabled": False, "authenticated": True, "identity": "anonymous-dev"}
            )
        try:
            ident = _resolve_identity(request)
            return JSONResponse(
                {
                    "auth_enabled": True,
                    "authenticated": True,
                    "identity": str(ident["identity"]),
                }
            )
        except AuthError:
            return JSONResponse({"auth_enabled": True, "authenticated": False, "identity": None})

    async def auth_login(request: Request) -> JSONResponse:
        cfg = settings_override or get_settings()
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        token = str(body.get("token", "")).strip()
        if not token:
            return JSONResponse({"error": "Missing access token or API key"}, status_code=400)
        client_host = request.client.host if request.client else "unknown"
        if not limiter.check(f"login:{client_host}"):
            return JSONResponse({"error": "Too many login attempts"}, status_code=429)

        if token.startswith("ApiKey "):
            auth_hdr = token
            x_key: str | None = None
        else:
            auth_hdr = token if token.startswith("Bearer ") else f"Bearer {token}"
            x_key = token
        try:
            ident = verify_credentials(auth_hdr, settings=cfg, x_api_key=x_key)
        except AuthError:
            return JSONResponse({"error": "Invalid API key or token"}, status_code=401)

        sid = secrets.token_urlsafe(32)
        sessions[sid] = {
            "identity": str(ident["identity"]),
            "permissions": list(ident.get("permissions", [])),
            "expires_at": time.time() + 12 * 3600,
        }
        resp = JSONResponse({"authenticated": True, "identity": str(ident["identity"])})
        resp.set_cookie(
            key=_SESSION_COOKIE,
            value=sid,
            max_age=12 * 3600,
            httponly=True,
            samesite="lax",
            secure=(cfg.env != "dev"),
            path="/",
        )
        return resp

    async def auth_logout(request: Request) -> JSONResponse:
        sid = request.cookies.get(_SESSION_COOKIE)
        if sid:
            sessions.pop(sid, None)
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(_SESSION_COOKIE, path="/")
        return resp

    async def ui(_request: Request) -> HTMLResponse:
        return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))

    async def ui_beta(_request: Request) -> HTMLResponse:
        return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))

    async def create_run(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        cfg_settings = settings_override or get_settings()
        body = await request.json()
        question = str(body.get("question", "")).strip()
        q_err = _validate_question(question, cfg_settings)
        if q_err is not None:
            return q_err
        thread_id = str(body.get("thread_id") or uuid.uuid4())
        t_err = _validate_thread_id(thread_id)
        if t_err is not None:
            return t_err
        own_err = _check_thread_access(thread_id, str(ident["identity"]), claim_if_new=True)
        if own_err is not None:
            return own_err
        run_id = str(uuid.uuid4())
        raw_cfg = dict(body.get("configurable") or {})
        scope_val = str(body.get("search_scope") or raw_cfg.get("search_scope") or "").lower()
        if scope_val in ("web", "hybrid", "internal"):
            raw_cfg["search_scope"] = scope_val
        zones_val = body.get("zones") or raw_cfg.get("knowledge_zones")
        if isinstance(zones_val, str):
            zones_val = [normalize_zone(z) for z in zones_val.split(",") if z.strip()]
        elif isinstance(zones_val, list):
            zones_val = [normalize_zone(str(z)) for z in zones_val if str(z).strip()]
        if zones_val:
            raw_cfg["knowledge_zones"] = zones_val
        raw_cfg["knowledge_owner_id"] = str(ident["identity"])
        raw_cfg["knowledge_base_path"] = str(kb.db_path)
        thread_configs[thread_id] = raw_cfg
        cfg = build_trace_config(
            run_id=run_id,
            thread_id=thread_id,
            configurable=raw_cfg,
        )
        out = await dra_graph.ainvoke({"messages": [HumanMessage(content=question)]}, config=cfg)
        payload = _format_run_response(thread_id, run_id, out)
        artifacts[thread_id] = payload
        return JSONResponse(payload)

    def _extract_token_text(msg: Any) -> str:
        if not isinstance(msg, (AIMessage, AIMessageChunk)):
            return ""
        content = getattr(msg, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            return "".join(parts)
        return ""

    def _stream_response(
        graph_input: Any,
        cfg: RunnableConfig,
        thread_id: str,
        run_id: str,
    ) -> StreamingResponse:
        async def _events() -> AsyncIterator[str]:
            wrote_tokens = False
            try:
                async for item in dra_graph.astream(
                    graph_input,
                    config=cfg,
                    stream_mode=["updates", "messages"],
                ):
                    if (
                        isinstance(item, tuple)
                        and len(item) == 2
                        and item[0] in ("updates", "messages")
                    ):
                        mode, data = item
                    else:
                        mode, data = "updates", item

                    if mode == "messages":
                        msg_chunk, metadata = data
                        if isinstance(metadata, dict) and metadata.get("langgraph_node") == "write":
                            delta = _extract_token_text(msg_chunk)
                            if delta:
                                wrote_tokens = True
                                yield f"data: {json.dumps({'event': 'token', 'text': delta})}\n\n"
                        continue

                    if isinstance(data, dict):
                        for node_name, update in data.items():
                            event_data = {
                                "event": "phase",
                                "node": node_name,
                                **_summarize_node_update(node_name, update),
                            }
                            yield f"data: {json.dumps(event_data)}\n\n"
                            if (
                                node_name == "verify"
                                and wrote_tokens
                                and isinstance(update, dict)
                                and getattr(update.get("verification"), "needs_rewrite", False)
                            ):
                                wrote_tokens = False
                                yield f"data: {json.dumps({'event': 'token_reset'})}\n\n"

                snapshot = await dra_graph.aget_state(cfg)
                state_vals = dict(snapshot.values)
                if snapshot.tasks and snapshot.tasks[0].interrupts:
                    state_vals["__interrupt__"] = snapshot.tasks[0].interrupts
                payload = _format_run_response(thread_id, run_id, state_vals)
                artifacts[thread_id] = payload
                yield f"data: {json.dumps({'event': 'done', 'payload': payload})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'event': 'error', 'error': str(exc)})}\n\n"

        return StreamingResponse(
            _events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def stream_run(request: Request) -> Response:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        cfg_settings = settings_override or get_settings()
        thread_id = request.path_params["thread_id"]
        t_err = _validate_thread_id(thread_id)
        if t_err is not None:
            return t_err
        own_err = _check_thread_access(thread_id, str(ident["identity"]), claim_if_new=True)
        if own_err is not None:
            return own_err
        question = request.query_params.get("question", "").strip()
        q_err = _validate_question(question, cfg_settings)
        if q_err is not None:
            return q_err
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
        scope_param = request.query_params.get("search_scope", "web").lower()
        if scope_param in ("web", "hybrid", "internal"):
            configurable["search_scope"] = scope_param
        zones_raw = request.query_params.get("zones", "").strip()
        if zones_raw:
            configurable["knowledge_zones"] = [
                normalize_zone(z) for z in zones_raw.split(",") if z.strip()
            ]
        configurable["knowledge_owner_id"] = str(ident["identity"])
        configurable["knowledge_base_path"] = str(kb.db_path)
        thread_configs[thread_id] = configurable

        run_id = str(uuid.uuid4())
        cfg = build_trace_config(
            run_id=run_id,
            thread_id=thread_id,
            configurable=configurable,
        )
        return _stream_response(
            {"messages": [HumanMessage(content=question)]}, cfg, thread_id, run_id
        )

    async def resume_stream(request: Request) -> Response:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        thread_id = request.path_params["thread_id"]
        t_err = _validate_thread_id(thread_id)
        if t_err is not None:
            return t_err
        own_err = _check_thread_access(thread_id, str(ident["identity"]), claim_if_new=False)
        if own_err is not None:
            return own_err
        approved = request.query_params.get("approved", "true").lower() == "true"
        feedback_text = request.query_params.get("feedback", "").strip()[:1000]
        resume_payload: dict[str, Any] = {"approved": approved}
        if feedback_text:
            resume_payload["feedback"] = feedback_text
        run_id = str(uuid.uuid4())
        cfg = build_trace_config(
            run_id=run_id,
            thread_id=thread_id,
            configurable=thread_configs.get(thread_id, {}),
        )
        return _stream_response(Command(resume=resume_payload), cfg, thread_id, run_id)

    async def resume_run(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        thread_id = request.path_params["thread_id"]
        t_err = _validate_thread_id(thread_id)
        if t_err is not None:
            return t_err
        own_err = _check_thread_access(thread_id, str(ident["identity"]), claim_if_new=False)
        if own_err is not None:
            return own_err
        body = await request.json()
        run_id = str(uuid.uuid4())
        cfg = build_trace_config(
            run_id=run_id,
            thread_id=thread_id,
            configurable=thread_configs.get(thread_id, {}),
        )
        out = await dra_graph.ainvoke(Command(resume=body), config=cfg)
        payload = _format_run_response(thread_id, run_id, out)
        artifacts[thread_id] = payload
        return JSONResponse(payload)

    async def export_run(request: Request) -> Response:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        thread_id = request.path_params["thread_id"]
        t_err = _validate_thread_id(thread_id)
        if t_err is not None:
            return t_err
        own_err = _check_thread_access(thread_id, str(ident["identity"]), claim_if_new=False)
        if own_err is not None:
            return own_err
        fmt = request.query_params.get("format", "md").lower()
        payload = artifacts.get(thread_id)
        if not payload or not payload.get("report_markdown"):
            return JSONResponse({"error": "Report not found for thread"}, status_code=404)
        md = str(payload["report_markdown"])
        if fmt == "pdf":
            brief = payload.get("brief") if isinstance(payload.get("brief"), dict) else None
            doc_title = (brief or {}).get("title") or f"Rapport {thread_id[:8]}"
            pdf_bytes = export_markdown_to_pdf_bytes(
                md,
                title=str(doc_title),
                sources=payload.get("sources"),
                verification=payload.get("verification"),
                budget=payload.get("budget"),
                brief=brief,
                plan=payload.get("plan"),
            )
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

    async def export_payload_pdf(request: Request) -> Response:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        body = await request.json()
        md = str(body.get("report_markdown") or "").strip()
        if not md:
            return JSONResponse({"error": "Missing report_markdown"}, status_code=400)
        brief = body.get("brief") if isinstance(body.get("brief"), dict) else None
        doc_title = str(body.get("title") or (brief or {}).get("title") or "Deep Research Report")
        pdf_bytes = export_markdown_to_pdf_bytes(
            md,
            title=doc_title,
            sources=body.get("sources"),
            verification=body.get("verification"),
            budget=body.get("budget"),
            brief=brief,
            plan=body.get("plan"),
        )
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="rapport-recherche.pdf"'},
        )

    async def feedback(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        body = await request.json()
        rec = submit_user_feedback(
            run_id=str(body.get("run_id", "")),
            score=int(body.get("score", 0)),
            comment=str(body.get("comment", ""))[:1000],
            question=str(body.get("question", ""))[:2000],
        )
        return JSONResponse(rec)

    async def kb_list(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        zone = request.query_params.get("zone") or None
        owner = str(ident["identity"])
        return JSONResponse(
            {
                "documents": kb.list_documents(zone=zone, owner_id=owner),
                "zones": kb.list_zones(owner_id=owner),
            }
        )

    async def kb_upload(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        cfg_settings = settings_override or get_settings()
        owner = str(ident["identity"])
        form = await request.form()
        zone = normalize_zone(str(form.get("zone", "general")))
        files = form.getlist("file") or form.getlist("files")
        if not files:
            return JSONResponse({"error": "No file provided in form field 'file'"}, status_code=400)
        uploaded: list[dict[str, Any]] = []
        for item in files:
            filename = str(getattr(item, "filename", "") or "").strip()
            if not filename or not hasattr(item, "read"):
                continue
            raw = await item.read()  # type: ignore[union-attr]
            try:
                rec = kb.ingest_file(
                    filename,
                    raw,
                    zone=zone,
                    owner_id=owner,
                    content_type=str(getattr(item, "content_type", "") or ""),
                    max_bytes=cfg_settings.knowledge_max_file_bytes,
                )
                uploaded.append(rec)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        if not uploaded:
            return JSONResponse({"error": "No readable file found"}, status_code=400)
        return JSONResponse(
            {
                "uploaded": uploaded,
                "documents": kb.list_documents(owner_id=owner),
                "zones": kb.list_zones(owner_id=owner),
            }
        )

    async def kb_delete(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        doc_id = str(request.path_params["doc_id"])
        owner = str(ident["identity"])
        deleted = kb.delete_document(doc_id, owner_id=owner)
        if not deleted:
            return JSONResponse({"error": "Document not found or forbidden"}, status_code=404)
        return JSONResponse(
            {
                "deleted": doc_id,
                "documents": kb.list_documents(owner_id=owner),
                "zones": kb.list_zones(owner_id=owner),
            }
        )

    async def kb_search(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        query = request.query_params.get("q", "").strip()
        zone = request.query_params.get("zone", "").strip()
        zones = [normalize_zone(zone)] if zone else None
        try:
            top_k = max(1, min(12, int(request.query_params.get("top_k", "5"))))
        except ValueError:
            top_k = 5
        owner = str(ident["identity"])
        if not query or is_overview_query(query):
            hits = await kb.read_document(
                None, start_chunk=0, limit=top_k, zones=zones, owner_id=owner
            )
        else:
            hits = await kb.retrieve(query, top_k=top_k, zones=zones, owner_id=owner)
        return JSONResponse(
            {
                "results": [
                    {
                        "source_id": h.source_id,
                        "url": h.url,
                        "title": h.title,
                        "snippet": h.snippet,
                        "score": h.score,
                    }
                    for h in hits
                ]
            }
        )

    async def kb_preview(request: Request) -> JSONResponse:
        ident, err = _authorize(request)
        if err is not None or ident is None:
            return err or JSONResponse({"error": "Unauthorized"}, status_code=401)
        doc_id = str(request.path_params["doc_id"])
        owner = str(ident["identity"])
        hits = await kb.read_document(doc_id, start_chunk=0, limit=6, owner_id=owner)
        if not hits:
            return JSONResponse({"error": "Document not found or forbidden"}, status_code=404)
        return JSONResponse(
            {
                "doc_id": doc_id,
                "chunks": [
                    {
                        "url": h.url,
                        "title": h.title,
                        "snippet": h.snippet,
                    }
                    for h in hits
                ],
            }
        )

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/", ui, methods=["GET"]),
        Route("/beta", ui_beta, methods=["GET"]),
        Route("/api/auth/me", auth_me, methods=["GET"]),
        Route("/api/auth/login", auth_login, methods=["POST"]),
        Route("/api/auth/logout", auth_logout, methods=["POST"]),
        Route("/api/kb/documents", kb_list, methods=["GET"]),
        Route("/api/kb/upload", kb_upload, methods=["POST"]),
        Route("/api/kb/search", kb_search, methods=["GET"]),
        Route("/api/kb/documents/{doc_id}/preview", kb_preview, methods=["GET"]),
        Route("/api/kb/documents/{doc_id}", kb_delete, methods=["DELETE"]),
        Route("/api/runs", create_run, methods=["POST"]),
        Route("/api/runs/{thread_id}/stream", stream_run, methods=["GET"]),
        Route("/api/runs/{thread_id}/resume/stream", resume_stream, methods=["GET"]),
        Route("/api/runs/{thread_id}/resume", resume_run, methods=["POST"]),
        Route("/api/runs/{thread_id}/export", export_run, methods=["GET"]),
        Route("/api/export", export_payload_pdf, methods=["POST"]),
        Route("/api/feedback", feedback, methods=["POST"]),
    ]
    return Starlette(
        routes=routes,
        middleware=[Middleware(_SecurityHeadersMiddleware)],
    )
