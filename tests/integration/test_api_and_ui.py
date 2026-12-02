"""Integration tests for Starlette API, SSE streaming, HITL resume, MD/PDF export, feedback (T7)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from langgraph.checkpoint.memory import MemorySaver

from dra.api.app import create_app
from dra.config import Settings
from dra.graph import build_graph
from dra.observability.feedback import submit_user_feedback
from dra.providers.search import MockSearchProvider, SearchResult, make_source_id


async def test_api_ui_sse_hitl_export_and_feedback(tmp_path: Path) -> None:
    """Verify full API lifecycle: UI, SSE stream, HITL resume, MD/PDF export, and feedback."""
    from tests.integration.test_mvp_graph import _ScriptedRouterModel

    url = "https://duckdb.org/docs"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="DuckDB Docs",
                snippet="Out-of-core SQL engine.",
                score=0.95,
            )
        ]
    )
    router = _ScriptedRouterModel(clarify_first_need=False, sid=sid)
    dra_graph = build_graph(
        checkpointer=MemorySaver(),
        strong_model=router,
        medium_model=router,
        economy_model=router,
        search_provider=provider,
    )
    app = create_app(
        graph_instance=dra_graph,
        settings_override=Settings(api_auth_enabled=False),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 200 and h.json()["ok"] is True

        ui_resp = await client.get("/")
        assert ui_resp.status_code == 200 and "Deep Research Agent" in ui_resp.text
        assert "renderMarkdown" in ui_resp.text
        assert "sources-pane" in ui_resp.text
        assert "stripRedundantSources" in ui_resp.text
        assert "thumb-up-btn" in ui_resp.text
        assert "feedback-ack" not in ui_resp.text

        # SSE stream with HITL plan approval pause + depth preset + rich telemetry
        sse = await client.get(
            "/api/runs/thr-api-1/stream",
            params={
                "question": "Compare DuckDB and Polars",
                "require_plan_approval": "true",
                "allow_clarification": "false",
                "depth": "fast",
                "search_provider": "duckduckgo",
            },
        )
        assert sse.status_code == 200
        assert "awaiting_plan_approval" in sse.text
        assert '"brief"' in sse.text
        assert '"tasks"' in sse.text

        # Resume after plan approval
        resumed = await client.post("/api/runs/thr-api-1/resume", json={"approved": True})
        assert resumed.status_code == 200
        body = resumed.json()
        assert body["status"] == "completed"
        assert "[1]" in body["report_markdown"]
        assert body["verification"]["supported_ratio"] == 1.0
        assert body["sources"][0]["domain"] == "duckdb.org"

        # Export Markdown and PDF
        md_resp = await client.get("/api/runs/thr-api-1/export", params={"format": "md"})
        assert md_resp.status_code == 200
        assert "DuckDB" in md_resp.text

        pdf_resp = await client.get("/api/runs/thr-api-1/export", params={"format": "pdf"})
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF-1.4")

    # Test feedback helper with mocked LangSmith client
    recorded: list[dict[str, Any]] = []

    class _FakeLS:
        def create_feedback(self, **kwargs: Any) -> Any:
            recorded.append(kwargs)
            return SimpleNamespace(id="fb-1")

    q_path = tmp_path / "feedback_queue.jsonl"
    fb = submit_user_feedback(
        run_id="run-123",
        score=1,
        comment="Très précis",
        question="Compare DuckDB and Polars",
        client=_FakeLS(),
        queue_path=q_path,
    )
    assert fb["sent_to_langsmith"] is True
    assert len(recorded) == 1
    assert q_path.is_file()


async def test_sse_stream_emits_error_event_on_failure() -> None:
    """Verify SSE endpoint emits a clean `error` event instead of crashing ASGI."""

    class _FailingGraph:
        async def astream(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("boom during run")
            yield {}  # pragma: no cover

    app = create_app(
        graph_instance=_FailingGraph(),
        settings_override=Settings(api_auth_enabled=False),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/runs/thr-err/stream", params={"question": "test"})
        assert resp.status_code == 200
        assert '"event": "error"' in resp.text
        assert "boom during run" in resp.text
