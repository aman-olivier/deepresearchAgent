"""Supervisor nodes: parallel researcher execution and bounded gap loops (T2.5)."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from dra.agents.researcher import run_researcher_task
from dra.config import Settings
from dra.observability.logging import get_logger
from dra.prompts import load_prompt
from dra.providers.knowledge_base import EnterpriseKnowledgeBase
from dra.providers.models import aget_chat_model, invoke_structured
from dra.providers.search import PrivateRetriever, SearchProvider
from dra.state import (
    BudgetState,
    Finding,
    GapAssessment,
    ResearchBrief,
    ResearchPlan,
    ResearchState,
    ResearchTask,
    Source,
)
from dra.tools.search import build_search_provider, close_search_provider, get_search_calls_used

# Conservative DeepSeek rate (USD per 1M tokens)
INPUT_USD_PER_M = 0.27
OUTPUT_USD_PER_M = 1.10


def _compute_budget_update(
    current: BudgetState,
    deltas: list[BudgetState],
    settings: Settings,
    *,
    web_searches_delta: int = 0,
) -> BudgetState:
    in_tok = current.input_tokens + sum(d.input_tokens for d in deltas)
    out_tok = current.output_tokens + sum(d.output_tokens for d in deltas)
    tool_calls = current.tool_calls + sum(d.tool_calls for d in deltas)
    web_searches_used = current.web_searches_used + max(0, web_searches_delta)
    llm_calls = current.llm_calls + sum(d.llm_calls for d in deltas)
    cost = round(
        (in_tok / 1_000_000) * INPUT_USD_PER_M + (out_tok / 1_000_000) * OUTPUT_USD_PER_M, 6
    )

    deadline = current.deadline_epoch or (current.started_at_epoch + settings.max_duration_seconds)
    alert = current.budget_alert_triggered or (
        cost >= settings.max_cost_usd * settings.cost_alert_ratio
    )
    exhausted = current.budget_exhausted
    stop_reason = current.stop_reason
    if cost >= settings.max_cost_usd:
        exhausted = True
        stop_reason = f"Cost limit reached (${cost:.4f} >= ${settings.max_cost_usd:.2f})"
    elif time.time() >= deadline:
        exhausted = True
        stop_reason = f"Duration limit reached ({settings.max_duration_seconds}s)"

    return BudgetState(
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=cost,
        tool_calls=tool_calls,
        web_searches_used=web_searches_used,
        llm_calls=llm_calls,
        started_at_epoch=current.started_at_epoch,
        deadline_epoch=deadline,
        budget_alert_triggered=alert,
        budget_exhausted=exhausted,
        stop_reason=stop_reason,
    )


async def research_wave_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    search_provider: SearchProvider | None = None,
    private_retriever: PrivateRetriever | None = None,
    researcher_model: BaseChatModel | None = None,
    compressor_model: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Execute current `plan.tasks` in parallel using isolated researcher contexts."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.agents.supervisor")
    brief = state.get("brief") or ResearchBrief(
        title="Research", core_question="Answer user query."
    )
    plan = state.get("plan") or ResearchPlan(
        tasks=[
            ResearchTask(task_id="task-1", topic=brief.core_question, queries=[brief.core_question])
        ]
    )

    budget = state.get("budget") or BudgetState()
    if budget.budget_exhausted:
        logger.warning("research_wave_skipped_budget_exhausted", reason=budget.stop_reason)
        return {"iteration": state.get("iteration", 0) + 1}

    tasks = plan.tasks[: settings.max_parallel_researchers]
    sem = asyncio.Semaphore(settings.max_parallel_researchers)
    deadline = budget.deadline_epoch or (budget.started_at_epoch + settings.max_duration_seconds)

    remaining_searches = max(0, settings.max_web_searches_per_run - budget.web_searches_used)
    owned_provider = (
        build_search_provider(settings, max_searches=remaining_searches)
        if search_provider is None and settings.search_scope != "internal"
        else None
    )
    active_provider = search_provider or owned_provider
    owned_kb = (
        await asyncio.to_thread(EnterpriseKnowledgeBase, settings.knowledge_base_path)
        if private_retriever is None and settings.search_scope in ("internal", "hybrid")
        else None
    )
    active_retriever = private_retriever or owned_kb

    async def _bounded_run(
        task: ResearchTask,
    ) -> tuple[list[Finding], dict[str, Source], BudgetState]:
        async with sem:
            return await run_researcher_task(
                task,
                brief,
                settings=settings,
                config=config,
                search_provider=active_provider,
                private_retriever=active_retriever,
                researcher_model=researcher_model,
                compressor_model=compressor_model,
                deadline_epoch=deadline,
            )

    try:
        wave_results = await asyncio.gather(*(_bounded_run(t) for t in tasks))
        searches_delta = get_search_calls_used(owned_provider) if owned_provider else 0
    finally:
        if owned_provider is not None:
            await asyncio.to_thread(close_search_provider, owned_provider)
        if owned_kb is not None:
            await asyncio.to_thread(owned_kb.close)

    all_findings: list[Finding] = []
    merged_sources: dict[str, Source] = {}
    deltas: list[BudgetState] = []
    for findings, sources, b_delta in wave_results:
        all_findings.extend(findings)
        for sid, src in sources.items():
            prev = merged_sources.get(sid)
            if prev is None or src.reliability_score >= prev.reliability_score:
                merged_sources[sid] = src
        deltas.append(b_delta)

    updated_budget = _compute_budget_update(
        budget, deltas, settings, web_searches_delta=searches_delta
    )
    if updated_budget.budget_alert_triggered and not budget.budget_alert_triggered:
        logger.warning(
            "budget_alert_threshold_reached",
            estimated_cost_usd=updated_budget.estimated_cost_usd,
            max_cost_usd=settings.max_cost_usd,
        )

    next_iter = state.get("iteration", 0) + 1
    logger.info(
        "research_wave_completed",
        iteration=next_iter,
        new_findings=len(all_findings),
        new_sources=len(merged_sources),
        cost_usd=updated_budget.estimated_cost_usd,
    )
    return {
        "findings": all_findings,
        "sources": merged_sources,
        "budget": updated_budget,
        "iteration": next_iter,
    }


async def assess_gaps_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> Command[Literal["research_wave", "write"]]:
    """Evaluate collected findings against the brief and loop up to `max_gap_loops`."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.agents.supervisor")
    iteration = state.get("iteration", 0)
    budget = state.get("budget") or BudgetState()

    max_waves = min(settings.max_supervisor_iterations, 1 + settings.max_gap_loops)
    if budget.budget_exhausted or iteration >= max_waves:
        logger.info(
            "gap_loop_stopping",
            iteration=iteration,
            max_waves=max_waves,
            budget_exhausted=budget.budget_exhausted,
        )
        return Command(goto="write", update={"gaps": []})

    brief = state.get("brief") or ResearchBrief(
        title="Research", core_question="Answer user query."
    )
    findings = state.get("findings", [])
    findings_text = (
        "\n".join(
            f"- [{f.source_id}] ({f.sub_topic}) {f.claim} | Evidence: {f.evidence}"
            for f in findings
        )
        or "No findings collected yet."
    )

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt = load_prompt("supervisor").format(
        today=today,
        iteration=iteration,
        max_iterations=max_waves,
        max_tasks=settings.max_parallel_researchers,
        brief_json=brief.model_dump_json(indent=2),
        findings_text=findings_text[:15000],
    )

    model = await aget_chat_model("strong", settings=settings, override_model=model_override)
    assessment = await invoke_structured(
        model,
        GapAssessment,
        [HumanMessage(content=prompt)],
        max_retries=settings.max_structured_output_retries,
        config=config,
    )

    if not assessment.sufficient and assessment.follow_up_tasks:
        bounded_tasks = assessment.follow_up_tasks[: settings.max_parallel_researchers]
        next_plan = ResearchPlan(
            tasks=bounded_tasks,
            rationale="Follow-up gap closure",
        )
        logger.info("gap_loop_continuing", gaps=len(assessment.gaps), tasks=len(bounded_tasks))
        return Command(
            goto="research_wave",
            update={"gaps": assessment.gaps, "plan": next_plan},
        )

    logger.info("gap_loop_sufficient", findings_total=len(findings))
    return Command(goto="write", update={"gaps": []})


def make_research_wave_node(
    *,
    search_provider: SearchProvider | None = None,
    private_retriever: PrivateRetriever | None = None,
    researcher_model: BaseChatModel | None = None,
    compressor_model: BaseChatModel | None = None,
) -> Any:
    """Create a `research_wave` node bound to optional test overrides."""

    async def _node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        return await research_wave_node(
            state,
            config,
            search_provider=search_provider,
            private_retriever=private_retriever,
            researcher_model=researcher_model,
            compressor_model=compressor_model,
        )

    return _node


def make_assess_gaps_node(model_override: BaseChatModel | None = None) -> Any:
    """Create an `assess_gaps` node bound to an optional test model override."""

    async def _node(
        state: ResearchState, config: RunnableConfig
    ) -> Command[Literal["research_wave", "write"]]:
        return await assess_gaps_node(state, config, model_override=model_override)

    return _node
