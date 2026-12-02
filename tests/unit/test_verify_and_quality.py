"""Unit tests for claim verification (T4.1) and source quality curation (T4.2)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from dra.nodes.verify import find_invalid_citations, verify_node
from dra.providers.quality import canonicalize_url, curate_sources, is_potentially_stale
from dra.state import (
    BudgetState,
    Finding,
    ResearchBrief,
    ResearchState,
    Source,
    VerificationItem,
    VerificationReport,
)


class _FakeVerifyModel(BaseChatModel):
    report: VerificationReport

    @property
    def _llm_type(self) -> str:
        return "fake-verify"

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        return RunnableLambda(lambda _inp: self.report)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


def test_source_curation_deduplicates_filters_seo_and_warns_diversity() -> None:
    """Verify URL canonicalization, SEO filtering, staleness flag, and domain diversity warning."""
    assert (
        canonicalize_url("https://Example.COM/docs/?utm_source=x&b=2&a=1#sec")
        == "https://example.com/docs?a=1&b=2"
    )
    sources = {
        "S1": Source(
            source_id="S1",
            url="https://docs.langchain.com/langgraph?utm_source=test",
            domain="docs.langchain.com",
            reliability_score=0.92,
            source_type="official",
            published_date="2026-03-01",
        ),
        "S2": Source(
            source_id="S2",
            url="https://docs.langchain.com/langgraph/",
            domain="docs.langchain.com",
            reliability_score=0.70,
            source_type="official",
        ),
        "S3": Source(
            source_id="S3",
            url="https://gracker.ai/spam-post",
            domain="gracker.ai",
            reliability_score=0.75,
            source_type="unknown",
        ),
    }
    summary = curate_sources(sources)
    assert summary.total_deduplicated == 2
    assert summary.dropped_low_quality == 1
    assert "S1" in summary.curated_sources
    assert "S3" not in summary.curated_sources
    assert summary.unique_domains == 1

    old_src = Source(source_id="S4", url="https://old.org/a", published_date="2019-05-01")
    assert is_potentially_stale(old_src) is True
    assert is_potentially_stale(sources["S1"]) is False


async def test_verify_node_detects_invalid_citations_and_routes_rewrite() -> None:
    """Verify invalid `[n]` citations or low supported_ratio trigger one rewrite pass."""
    assert find_invalid_citations("Good [1] and bad [9].", max_valid_index=1) == [9]

    state: ResearchState = {
        "messages": [HumanMessage(content="Test")],
        "clarification": None,
        "clarification_asked": False,
        "brief": ResearchBrief(title="Test", core_question="Test?"),
        "plan": None,
        "findings": [Finding(claim="Claim 1", evidence="Ev 1", source_id="S1")],
        "sources": {
            "S1": Source(source_id="S1", url="https://docs.python.org/3/", reliability_score=0.9)
        },
        "gaps": [],
        "verification": None,
        "draft": "Claim 1 [1]. Unsupported claim [9].",
        "report": None,
        "budget": BudgetState(),
        "iteration": 1,
        "rewrite_count": 0,
        "prompt_hashes": {},
    }
    fake_report = VerificationReport(
        items=[
            VerificationItem(claim="Claim 1", source_id="S1", verdict="supported"),
            VerificationItem(claim="Unsupported claim", source_id=None, verdict="unsupported"),
        ],
        supported_ratio=0.5,
        needs_rewrite=True,
    )
    cmd = await verify_node(state, {}, model_override=_FakeVerifyModel(report=fake_report))
    assert cmd.goto == "write"
    assert cmd.update is not None
    assert cmd.update["rewrite_count"] == 1
