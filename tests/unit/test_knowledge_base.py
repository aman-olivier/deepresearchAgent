"""Unit tests for the zero-VRAM SQLite FTS5 knowledge base and internal isolation."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from dra.agents.researcher import ResearcherFindings, run_researcher_task
from dra.config import Settings
from dra.providers.knowledge_base import (
    EnterpriseKnowledgeBase,
    chunk_text,
    is_overview_query,
    normalize_zone,
)
from dra.providers.search import classify_domain
from dra.state import Finding, ResearchBrief, ResearchTask
from dra.tools.search import make_internal_read_tool, make_internal_search_tool


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid single-page PDF containing selectable ASCII text for pypdf tests."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_start = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


class _InternalOnlySpyModel(BaseChatModel):
    """Fake researcher model asserting only `internal_search` is attached in internal scope."""

    seen_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "internal-only-spy"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.seen_tool_names = [getattr(t, "name", str(t)) for t in tools]
        return self  # type: ignore[return-value]

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        return RunnableLambda(
            lambda _inp: ResearcherFindings(
                findings=[
                    Finding(
                        claim="Le plafond de remboursement transport est 450 euros.",
                        evidence="Note interne RH",
                        source_id="src_internal",
                    )
                ]
            )
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_content = str(messages[-1].content) if messages else ""
        if "Suggested initial queries" in last_content:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "internal_search",
                        "args": {"query": "plafond transport"},
                        "id": "call_kb_1",
                    }
                ],
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        else:
            msg = AIMessage(
                content="Trouvé dans la note interne RH.",
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_normalize_zone_and_chunk_text() -> None:
    assert normalize_zone("Ressources Humaines / 2026") == "ressources-humaines-2026"
    assert normalize_zone("   ") == "general"
    assert normalize_zone("Financé & Audit!") == "finance-audit"
    assert is_overview_query("Résume le document") is True
    assert is_overview_query("De quoi parle ce PDF ?") is True
    assert is_overview_query("plafond transport 2026") is False

    long_text = ("Mot clé confidentiel. " * 90).strip()
    chunks = chunk_text(long_text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


async def test_kb_ingest_pdf_json_zone_and_owner_isolation(tmp_path: Path) -> None:
    kb = EnterpriseKnowledgeBase(tmp_path / "kb.sqlite")
    try:
        pdf_bytes = _build_minimal_pdf("Politique interne teletravail 3 jours par semaine")
        doc_rh = kb.ingest_file(
            "charte-teletravail.pdf",
            pdf_bytes,
            zone="RH",
            owner_id="alice",
        )
        assert doc_rh["zone"] == "rh"
        assert doc_rh["chunk_count"] == 1

        kb.ingest_file(
            "budget.json",
            json.dumps({"budget_ia": "120000 EUR", "projet": "Apollo"}).encode("utf-8"),
            zone="finance",
            owner_id="alice",
        )
        kb.ingest_file(
            "secret-bob.txt",
            b"Politique secrete teletravail uniquement pour Bob.",
            zone="rh",
            owner_id="bob",
        )

        # Zone filtering + owner isolation
        rh_hits = await kb.retrieve("teletravail", zones=["rh"], owner_id="alice")
        assert len(rh_hits) == 1
        assert rh_hits[0].url.startswith("kb://rh/")
        assert "/p1" in rh_hits[0].url
        assert "3 jours" in rh_hits[0].snippet

        # Searching finance zone must not return RH documents
        fin_miss = await kb.retrieve("teletravail", zones=["finance"], owner_id="alice")
        assert fin_miss == []

        # Cross-owner deletion is rejected; owner deletion removes doc from FTS index
        assert kb.delete_document(doc_rh["doc_id"], owner_id="bob") is False
        assert kb.delete_document(doc_rh["doc_id"], owner_id="alice") is True
        assert await kb.retrieve("teletravail", zones=["rh"], owner_id="alice") == []

        # Zone summary & domain classification
        zones_alice = kb.list_zones(owner_id="alice")
        assert [z["zone"] for z in zones_alice] == ["finance"]
        assert classify_domain("kb://finance/doc-123/p2") == ("kb:finance", "official", 0.96)

        with pytest.raises(ValueError, match="Unsupported file type"):
            kb.ingest_file("video.mp4", b"fake", zone="general", owner_id="alice")
    finally:
        kb.close()


async def test_researcher_internal_scope_detaches_web_tools(tmp_path: Path) -> None:
    kb = EnterpriseKnowledgeBase(tmp_path / "kb_research.sqlite")
    kb.ingest_file(
        "note-frais.md",
        b"Le plafond transport annuel entreprise est fixe a 450 euros en 2026.",
        zone="rh",
        owner_id="alice",
    )
    spy_model = _InternalOnlySpyModel()
    cfg = Settings(
        search_scope="internal",
        knowledge_zones=["rh"],
        knowledge_owner_id="alice",
        knowledge_base_path=str(kb.db_path),
    )
    try:
        findings, sources, budget = await run_researcher_task(
            ResearchTask(
                task_id="t-internal",
                topic="Plafond transport",
                queries=["plafond transport"],
            ),
            ResearchBrief(
                title="Politique transport",
                core_question="Quel est le plafond transport ?",
                sub_questions=["Plafond 2026"],
                language="fr",
            ),
            settings=cfg,
            private_retriever=kb,
            researcher_model=spy_model,
            compressor_model=spy_model,
        )
    finally:
        kb.close()

    assert set(spy_model.seen_tool_names) == {
        "internal_search",
        "list_internal_documents",
        "read_internal_document",
        "think",
    }
    assert isinstance(findings, list)
    assert any(s.url.startswith("kb://rh/") for s in sources.values())
    assert budget.tool_calls == 1


async def test_internal_overview_fallback_and_direct_read(tmp_path: Path) -> None:
    kb = EnterpriseKnowledgeBase(tmp_path / "kb_summary.sqlite")
    try:
        doc = kb.ingest_file(
            "corsicef-corso.txt",
            b"Module 1 : Securite informatique et protection des donnees clients.",
            zone="formation",
            owner_id="alice",
        )
        sink: dict[str, Any] = {}
        search_tool = make_internal_search_tool(
            kb, source_sink=sink, zones=["formation"], owner_id="alice"
        )
        # Asking to summarize without knowing keywords must still return opening chunks
        summary_out = await search_tool.ainvoke({"query": "résume le document"})
        assert "Securite informatique" in summary_out
        assert len(sink) == 1

        read_tool = make_internal_read_tool(
            kb, source_sink=sink, zones=["formation"], owner_id="alice"
        )
        read_out = await read_tool.ainvoke({"doc_id_or_name": doc["doc_id"], "limit": 4})
        assert "Module 1" in read_out
    finally:
        kb.close()
