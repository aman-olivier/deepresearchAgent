"""Verification node: claim-by-claim audit, citation check, and rewrite/gap routing (T4.1)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from dra.config import Settings
from dra.observability.logging import get_logger
from dra.prompts import load_prompt
from dra.providers.models import aget_chat_model, invoke_structured
from dra.providers.quality import curate_sources
from dra.state import (
    BudgetState,
    ResearchPlan,
    ResearchState,
    ResearchTask,
    VerificationItem,
    VerificationReport,
)

CITATION_NUM_RE = re.compile(r"\[(\d+)\]")


def find_invalid_citations(markdown: str, max_valid_index: int) -> list[int]:
    """Return any `[n]` inline citations outside `1..max_valid_index`."""
    found = {int(m.group(1)) for m in CITATION_NUM_RE.finditer(markdown)}
    return sorted(n for n in found if n < 1 or n > max_valid_index)


async def verify_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> Command[Literal["research_wave", "write", "finalize"]]:
    """Audit draft claims against findings & sources, triggering rewrite or gap search if needed."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.nodes.verify")

    draft = state.get("draft") or ""
    raw_sources = state.get("sources", {})
    curated = curate_sources(raw_sources).curated_sources
    ordered_sources = sorted(
        curated.values(),
        key=lambda s: (-s.reliability_score, s.source_id),
    )[:35]
    index_map = {src.source_id: idx for idx, src in enumerate(ordered_sources, start=1)}
    findings = state.get("findings", [])
    rewrite_count = state.get("rewrite_count", 0)
    iteration = state.get("iteration", 0)
    budget = state.get("budget") or BudgetState()

    if not settings.enable_verification or not draft.strip():
        return Command(
            goto="finalize",
            update={
                "verification": VerificationReport(
                    items=[], supported_ratio=1.0, needs_rewrite=False
                )
            },
        )

    invalid_cites = find_invalid_citations(draft, len(ordered_sources))
    findings_text = (
        "\n".join(
            f"- [{index_map[f.source_id]}] ({f.source_id}) {f.claim} | Evidence: {f.evidence}"
            for f in findings
            if f.source_id in index_map
        )
        or "None"
    )
    sources_text = (
        "\n".join(
            f"[{index_map[src.source_id]}] {src.source_id}: {src.title or src.url} ({src.url}) "
            f"[type={src.source_type}, rel={src.reliability_score}]"
            for src in ordered_sources
        )
        or "None"
    )

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt = load_prompt("verify").format(
        today=today,
        draft=draft[:18000],
        findings_text=findings_text[:20000],
        sources_text=sources_text[:8000],
    )
    model = await aget_chat_model("strong", settings=settings, override_model=model_override)
    report = await invoke_structured(
        model,
        VerificationReport,
        [HumanMessage(content=prompt)],
        max_retries=settings.max_structured_output_retries,
        config=config,
    )

    needs_rewrite = report.needs_rewrite or report.supported_ratio < 0.9 or bool(invalid_cites)
    if invalid_cites:
        report = report.model_copy(
            update={
                "needs_rewrite": True,
                "items": [
                    *report.items,
                    *[
                        VerificationItem(
                            claim=f"Invalid citation index [{n}]",
                            source_id=None,
                            verdict="unsupported",
                            note="Out-of-range citation index; remove or fix.",
                        )
                        for n in invalid_cites
                    ],
                ],
            }
        )

    max_waves = min(settings.max_supervisor_iterations, 1 + settings.max_gap_loops)
    if (
        needs_rewrite
        and report.follow_up_gaps
        and not budget.budget_exhausted
        and iteration < max_waves
        and rewrite_count == 0
    ):
        tasks = [
            ResearchTask(
                task_id=f"verify-gap-{idx}",
                topic=gap,
                queries=[gap],
            )
            for idx, gap in enumerate(report.follow_up_gaps[: settings.max_parallel_researchers], 1)
        ]
        logger.info("verify_requesting_followup_research", gaps=len(tasks))
        return Command(
            goto="research_wave",
            update={
                "verification": report,
                "plan": ResearchPlan(tasks=tasks, rationale="Verification gap closure"),
                "rewrite_count": rewrite_count + 1,
            },
        )

    if needs_rewrite and rewrite_count < 1:
        logger.info(
            "verify_requesting_rewrite",
            supported_ratio=report.supported_ratio,
            invalid_cites=invalid_cites,
        )
        return Command(
            goto="write",
            update={
                "verification": report,
                "rewrite_count": rewrite_count + 1,
            },
        )

    logger.info("verify_passed", supported_ratio=report.supported_ratio)
    return Command(goto="finalize", update={"verification": report})


def make_verify_node(model_override: BaseChatModel | None = None) -> Any:
    """Create a `verify` node bound to an optional test model override."""

    async def _node(
        state: ResearchState, config: RunnableConfig
    ) -> Command[Literal["research_wave", "write", "finalize"]]:
        return await verify_node(state, config, model_override=model_override)

    return _node
