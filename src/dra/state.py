"""Graph state definitions and Pydantic structured output schemas (T2.1)."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


class ClarificationDecision(BaseModel):
    """Structured decision from the `clarify` node (at most 1 clarifying question)."""

    need_clarification: bool = Field(
        default=False,
        description="True only when ambiguity would cause wasted or wrong research.",
    )
    detected_language: Literal["fr", "en"] = Field(
        default="en",
        description="Language of the user's request ('fr' or 'en').",
    )
    question: str = Field(
        default="",
        description="At most ONE concise clarifying question in detected_language.",
    )
    verification: str = Field(
        default="Scope is clear; proceeding to research brief.",
        description="Short confirmation when no clarification is needed.",
    )


class ResearchBrief(BaseModel):
    """Normalized research brief acting as single source of truth for the run."""

    title: str = Field(description="Concise title summarizing the research objective.")
    core_question: str = Field(description="Primary open-ended question to answer.")
    sub_questions: list[str] = Field(
        default_factory=list,
        description="Concrete sub-questions that must be answered.",
    )
    scope: str = Field(default="", description="Included and excluded scope boundaries.")
    constraints: list[str] = Field(
        default_factory=list,
        description="Temporal, geographic, or source-quality constraints.",
    )
    success_criteria: list[str] = Field(
        default_factory=list,
        description="Criteria defining a complete, verifiable answer.",
    )
    language: Literal["fr", "en"] = Field(
        default="en",
        description="Target language for the final report.",
    )


class ResearchTask(BaseModel):
    """Single focused investigation task assigned to an isolated researcher."""

    task_id: str = Field(description="Stable identifier such as 'task-1'.")
    topic: str = Field(description="Focused sub-topic for the researcher.")
    queries: list[str] = Field(
        default_factory=list,
        description="Initial search queries suggested for this sub-topic.",
    )
    preferred_sources: Literal["web", "academic", "both"] = Field(
        default="web",
        description="Recommended search channel.",
    )


class ResearchPlan(BaseModel):
    """Execution plan decomposing the ResearchBrief into parallelizable tasks."""

    tasks: list[ResearchTask] = Field(
        default_factory=list,
        description="Focused sub-tasks to execute in parallel.",
    )
    rationale: str = Field(
        default="",
        description="Why this decomposition covers the brief efficiently.",
    )
    requires_academic_search: bool = Field(
        default=False,
        description="True when peer-reviewed / arXiv literature should be queried.",
    )


class Source(BaseModel):
    """Verified or discovered external source referenced strictly by `source_id`."""

    source_id: str = Field(description="Unique deterministic identifier, e.g. 'S1'.")
    url: str = Field(description="Canonical HTTP(S) URL of the source.")
    title: str = Field(default="", description="Page or paper title.")
    snippet: str = Field(default="", description="Relevant excerpt or abstract.")
    published_date: str | None = Field(default=None, description="ISO or human date if known.")
    domain: str = Field(default="", description="Normalized hostname.")
    reliability_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Heuristic reliability score (0.0 to 1.0).",
    )
    source_type: Literal["official", "academic", "news", "secondary", "unknown"] = "unknown"


class Finding(BaseModel):
    """Atomic evidence-backed finding extracted by a researcher."""

    claim: str = Field(description="Specific factual or analytical claim.")
    evidence: str = Field(description="Supporting excerpt or quantitative detail from the source.")
    source_id: str = Field(description="Identifier of the source supporting this claim.")
    sub_topic: str = Field(default="", description="Sub-topic or task_id that produced this.")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class GapAssessment(BaseModel):
    """Supervisor evaluation of remaining knowledge gaps after a research wave."""

    sufficient: bool = Field(
        default=True,
        description="True when collected findings cover the brief sufficiently.",
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="Specific remaining gaps requiring follow-up tasks.",
    )
    follow_up_tasks: list[ResearchTask] = Field(
        default_factory=list,
        description="Targeted follow-up tasks if `sufficient` is False.",
    )


class VerificationItem(BaseModel):
    """Verification judgment for a single factual claim in the draft."""

    claim: str
    source_id: str | None = None
    verdict: Literal["supported", "unsupported", "contradictory"] = "unsupported"
    note: str = ""


class VerificationReport(BaseModel):
    """Aggregated verification result over a draft report."""

    items: list[VerificationItem] = Field(default_factory=list)
    supported_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_rewrite: bool = False
    follow_up_gaps: list[str] = Field(default_factory=list)


class Report(BaseModel):
    """Final deliverable produced by the writer and finalize nodes."""

    title: str
    markdown: str
    cited_source_ids: list[str] = Field(default_factory=list)
    language: Literal["fr", "en"] = "en"
    limitations: list[str] = Field(default_factory=list)


class BudgetState(BaseModel):
    """Operational budget counters tracked across the run."""

    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    tool_calls: int = 0
    web_searches_used: int = 0
    llm_calls: int = 0
    started_at_epoch: float = Field(default_factory=time.time)
    deadline_epoch: float = 0.0
    budget_alert_triggered: bool = False
    budget_exhausted: bool = False
    stop_reason: str | None = None


def merge_sources(
    existing: dict[str, Source] | None,
    incoming: dict[str, Source] | None,
) -> dict[str, Source]:
    """Merge source dictionaries preserving higher reliability entries on collision."""
    merged: dict[str, Source] = dict(existing or {})
    for key, src in (incoming or {}).items():
        prev = merged.get(key)
        if prev is None or src.reliability_score >= prev.reliability_score:
            merged[key] = src
    return merged


def merge_budget(
    existing: BudgetState | None,
    incoming: BudgetState | None,
) -> BudgetState:
    """Merge budget snapshots by taking monotonic maxima across counters."""
    if existing is None:
        return incoming or BudgetState()
    if incoming is None:
        return existing
    return BudgetState(
        input_tokens=max(existing.input_tokens, incoming.input_tokens),
        output_tokens=max(existing.output_tokens, incoming.output_tokens),
        estimated_cost_usd=max(existing.estimated_cost_usd, incoming.estimated_cost_usd),
        tool_calls=max(existing.tool_calls, incoming.tool_calls),
        web_searches_used=max(existing.web_searches_used, incoming.web_searches_used),
        llm_calls=max(existing.llm_calls, incoming.llm_calls),
        started_at_epoch=min(existing.started_at_epoch, incoming.started_at_epoch),
        deadline_epoch=max(existing.deadline_epoch, incoming.deadline_epoch),
        budget_alert_triggered=existing.budget_alert_triggered or incoming.budget_alert_triggered,
        budget_exhausted=existing.budget_exhausted or incoming.budget_exhausted,
        stop_reason=incoming.stop_reason or existing.stop_reason,
    )


class ResearchState(MessagesState):
    """Outer LangGraph workflow state."""

    clarification: ClarificationDecision | None
    clarification_asked: bool
    brief: ResearchBrief | None
    plan: ResearchPlan | None
    findings: Annotated[list[Finding], operator.add]
    sources: Annotated[dict[str, Source], merge_sources]
    gaps: list[str]
    verification: VerificationReport | None
    draft: str | None
    report: Report | None
    budget: Annotated[BudgetState, merge_budget]
    iteration: int
    rewrite_count: int
    prompt_hashes: dict[str, str]
