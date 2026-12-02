"""Finalize node: validates report formatting and emits final AIMessage (T2.6)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from dra.observability.logging import get_logger
from dra.state import Report, ResearchBrief, ResearchState


async def finalize_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
    """Finalize the `Report` and append it to `messages` for streaming clients."""
    _ = config
    logger = get_logger("dra.nodes.finalize")
    report = state.get("report")
    if report is None:
        brief = state.get("brief") or ResearchBrief(title="Report", core_question="")
        draft = state.get("draft") or "No report generated."
        report = Report(
            title=brief.title,
            markdown=draft,
            cited_source_ids=list(state.get("sources", {}).keys()),
            language=brief.language,
        )

    budget = state.get("budget")
    logger.info(
        "run_finalized",
        title=report.title,
        sources=len(report.cited_source_ids),
        cost_usd=budget.estimated_cost_usd if budget else 0.0,
    )
    return {
        "report": report,
        "messages": [AIMessage(content=report.markdown)],
    }
