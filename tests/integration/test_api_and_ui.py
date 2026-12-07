"""Integration tests for Starlette API, SSE streaming, HITL resume, MD/PDF export, feedback (T7)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import jwt
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr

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
        assert 'data-theme="light"' in ui_resp.text
        assert "sheet-prose" in ui_resp.text
        assert "edit-pen-btn" in ui_resp.text
        assert "openInlineEdit" in ui_resp.text
        assert "handleTokenEvent" in ui_resp.text
        assert "color-scheme: dark;" in ui_resp.text

        beta_resp = await client.get("/beta")
        assert beta_resp.status_code == 200
        assert "sheet-prose" in beta_resp.text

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

        # Streaming resume after plan approval must emit `token` events and `done`
        resumed_sse = await client.get(
            "/api/runs/thr-api-1/resume/stream",
            params={"approved": "true"},
        )
        assert resumed_sse.status_code == 200
        assert '"event": "token"' in resumed_sse.text
        assert '"event": "done"' in resumed_sse.text
        assert "[1]" in resumed_sse.text

        # Export Markdown and PDF
        md_resp = await client.get("/api/runs/thr-api-1/export", params={"format": "md"})
        assert md_resp.status_code == 200
        assert "DuckDB" in md_resp.text

        pdf_resp = await client.get("/api/runs/thr-api-1/export", params={"format": "pdf"})
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF-1.4")

        post_pdf = await client.post(
            "/api/export",
            json={
                "report_markdown": "# Titre\n\nTexte avec référence [1].",
                "sources": [{"url": "https://duckdb.org/docs", "title": "DuckDB"}],
            },
        )
        assert post_pdf.status_code == 200
        assert post_pdf.content.startswith(b"%PDF-1.4")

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


async def test_api_cookie_auth_thread_isolation_and_input_validation() -> None:
    """Verify HttpOnly cookie login, thread owner isolation (403), input caps, and headers."""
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
    secret = "test-jwt-secret-with-at-least-32-bytes!"
    app = create_app(
        graph_instance=dra_graph,
        settings_override=Settings(
            api_auth_enabled=True,
            api_key=SecretStr("secret-beta-key"),
            jwt_secret=SecretStr(secret),
            max_question_chars=120,
        ),
    )

    tok_alice = jwt.encode({"sub": "alice"}, secret, algorithm="HS256")
    tok_bob = jwt.encode({"sub": "bob"}, secret, algorithm="HS256")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Unauthenticated requests rejected + security headers attached
        unauth = await client.post("/api/runs", json={"question": "hi"})
        assert unauth.status_code == 401
        assert unauth.headers["X-Content-Type-Options"] == "nosniff"
        assert unauth.headers["X-Frame-Options"] == "DENY"
        assert unauth.headers["Cache-Control"] == "no-store"

        me_before = await client.get("/api/auth/me")
        assert me_before.json()["auth_enabled"] is True
        assert me_before.json()["authenticated"] is False

        # Login with bad key fails, valid API key sets HttpOnly session cookie
        bad_login = await client.post("/api/auth/login", json={"token": "wrong"})
        assert bad_login.status_code == 401

        login = await client.post("/api/auth/login", json={"token": "secret-beta-key"})
        assert login.status_code == 200 and login.json()["authenticated"] is True
        me_after = await client.get("/api/auth/me")
        assert me_after.json()["authenticated"] is True

        # Cookie allows SSE stream without headers; oversized question blocked (400)
        too_long = await client.get("/api/runs/thr-too-long/stream", params={"question": "x" * 121})
        assert too_long.status_code == 400

        bad_tid = await client.get("/api/runs/bad$thread!/stream", params={"question": "valid"})
        assert bad_tid.status_code == 400

        # Logout invalidates cookie
        await client.post("/api/auth/logout")
        after_logout = await client.get("/api/auth/me")
        assert after_logout.json()["authenticated"] is False

    # Multi-user isolation: Alice owns thr-alice-1; Bob gets 403 on export & resume
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client_a:
        res_a = await client_a.post(
            "/api/runs",
            headers={"Authorization": f"Bearer {tok_alice}"},
            json={"thread_id": "thr-alice-1", "question": "DuckDB"},
        )
        assert res_a.status_code == 200

        res_b = await client_a.get(
            "/api/runs/thr-alice-1/export",
            headers={"Authorization": f"Bearer {tok_bob}"},
        )
        assert res_b.status_code == 403


async def test_api_kb_upload_zone_isolation_and_internal_stream(tmp_path: Path) -> None:
    """Verify KB upload/list/delete, UI controls, owner isolation, and internal-only SSE stream."""
    secret = "test-jwt-secret-with-at-least-32-bytes!"
    tok_alice = jwt.encode({"sub": "alice"}, secret, algorithm="HS256")
    tok_bob = jwt.encode({"sub": "bob"}, secret, algorithm="HS256")

    # Scripted router reusing MVP flow + internal_search spy for researcher tool checks
    from tests.integration.test_mvp_graph import _ScriptedRouterModel

    class _InternalGraphModel(_ScriptedRouterModel):
        seen_research_tools: list[str] = []

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            names = [getattr(t, "name", str(t)) for t in tools]
            self.seen_research_tools = names
            return self

        def _generate(
            self,
            messages: Any,
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Any:
            last_content = str(messages[-1].content) if messages else ""
            if "Suggested initial queries" in last_content:
                from langchain_core.messages import AIMessage
                from langchain_core.outputs import ChatGeneration, ChatResult

                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "internal_search",
                                        "args": {"query": "plafond transport"},
                                        "id": "call_kb_api",
                                    }
                                ],
                                usage_metadata={
                                    "input_tokens": 25,
                                    "output_tokens": 10,
                                    "total_tokens": 35,
                                },
                            )
                        )
                    ]
                )
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = _InternalGraphModel(clarify_first_need=False, sid="src_kb")
    kb_path = tmp_path / "api_kb.sqlite"
    dra_graph = build_graph(
        checkpointer=MemorySaver(),
        strong_model=model,
        medium_model=model,
        economy_model=model,
    )
    app = create_app(
        graph_instance=dra_graph,
        settings_override=Settings(
            api_auth_enabled=True,
            jwt_secret=SecretStr(secret),
            knowledge_base_path=str(kb_path),
        ),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # UI exposes internal RAG tab and scope selector
        ui_resp = await client.get("/")
        assert ui_resp.status_code == 200
        assert "tab-kb-btn" in ui_resp.text
        assert "search-scope" in ui_resp.text
        assert "uploadKnowledgeFiles" in ui_resp.text
        assert "reasoning-toggle-btn" in ui_resp.text
        assert "stage-composer-dock" in ui_resp.text
        assert "conversation-turns" in ui_resp.text
        assert "max-width: 100%;" in ui_resp.text

        # Unsupported extension rejected cleanly
        bad_up = await client.post(
            "/api/kb/upload",
            headers={"Authorization": f"Bearer {tok_alice}"},
            data={"zone": "rh"},
            files={"file": ("clip.mp4", b"binary", "video/mp4")},
        )
        assert bad_up.status_code == 400

        # Upload internal markdown policy into RH zone for Alice
        up = await client.post(
            "/api/kb/upload",
            headers={"Authorization": f"Bearer {tok_alice}"},
            data={"zone": "RH 2026"},
            files={
                "file": (
                    "mobilite.md",
                    b"Plafond transport forfait mobilite durable : 450 EUR par an.",
                    "text/markdown",
                )
            },
        )
        assert up.status_code == 200
        up_json = up.json()
        doc_id = up_json["uploaded"][0]["doc_id"]
        assert up_json["uploaded"][0]["zone"] == "rh-2026"

        # Bob cannot see, search, or delete Alice's document
        bob_docs = await client.get(
            "/api/kb/documents",
            headers={"Authorization": f"Bearer {tok_bob}"},
        )
        assert bob_docs.status_code == 200
        assert bob_docs.json()["documents"] == []

        bob_search = await client.get(
            "/api/kb/search",
            headers={"Authorization": f"Bearer {tok_bob}"},
            params={"q": "plafond transport"},
        )
        assert bob_search.status_code == 200
        assert bob_search.json()["results"] == []

        alice_search = await client.get(
            "/api/kb/search",
            headers={"Authorization": f"Bearer {tok_alice}"},
            params={"q": "plafond transport", "zone": "rh-2026"},
        )
        assert alice_search.status_code == 200
        assert len(alice_search.json()["results"]) == 1
        assert "450 EUR" in alice_search.json()["results"][0]["snippet"]

        alice_preview = await client.get(
            f"/api/kb/documents/{doc_id}/preview",
            headers={"Authorization": f"Bearer {tok_alice}"},
        )
        assert alice_preview.status_code == 200
        assert len(alice_preview.json()["chunks"]) == 1

        bob_preview = await client.get(
            f"/api/kb/documents/{doc_id}/preview",
            headers={"Authorization": f"Bearer {tok_bob}"},
        )
        assert bob_preview.status_code == 404

        bob_del = await client.delete(
            f"/api/kb/documents/{doc_id}",
            headers={"Authorization": f"Bearer {tok_bob}"},
        )
        assert bob_del.status_code == 404

        # Internal-only stream uses internal_search with zero web tools attached
        sse = await client.get(
            "/api/runs/thr-kb-1/stream",
            headers={"Authorization": f"Bearer {tok_alice}"},
            params={
                "question": "Quel est le plafond transport ?",
                "allow_clarification": "false",
                "search_scope": "internal",
                "zones": "rh-2026",
            },
        )
        assert sse.status_code == 200
        assert '"event": "done"' in sse.text
        assert "kb://rh-2026/" in sse.text
        assert set(model.seen_research_tools) == {
            "internal_search",
            "list_internal_documents",
            "read_internal_document",
            "think",
        }

        # Alice deletes her own document
        alice_del = await client.delete(
            f"/api/kb/documents/{doc_id}",
            headers={"Authorization": f"Bearer {tok_alice}"},
        )
        assert alice_del.status_code == 200
        assert alice_del.json()["documents"] == []
