"""Single-writer node: synthesizes final Markdown report with [n] citations (T2.6)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from dra.config import Settings
from dra.observability.logging import get_logger
from dra.prompts import load_prompt
from dra.providers.models import aget_chat_model
from dra.providers.quality import curate_sources
from dra.state import BudgetState, Report, ResearchBrief, ResearchState, Source


def format_numbered_sources(
    sources: dict[str, Source],
    *,
    max_sources: int = 35,
) -> tuple[str, dict[str, int]]:
    """Order sources by reliability (top `max_sources`) and build `[n]` index mapping."""
    ordered = sorted(
        sources.values(),
        key=lambda s: (-s.reliability_score, s.source_id),
    )[:max_sources]
    index_map: dict[str, int] = {}
    lines: list[str] = []
    for idx, src in enumerate(ordered, start=1):
        index_map[src.source_id] = idx
        title = src.title or src.domain or src.url
        lines.append(f"[{idx}] (id={src.source_id}) {title} - {src.url}")
    return "\n".join(lines), index_map


async def write_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Write a cohesive single-pass Markdown report from brief, findings, and sources."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.nodes.write")
    brief = state.get("brief") or ResearchBrief(
        title="Research Report", core_question="Answer the user's question."
    )
    findings = state.get("findings", [])
    raw_sources = state.get("sources", {})
    quality_summary = curate_sources(raw_sources)
    sources = quality_summary.curated_sources
    budget = state.get("budget") or BudgetState()

    sources_text, index_map = format_numbered_sources(sources)
    findings_text = (
        "\n".join(
            f"- [{index_map[f.source_id]}] ({f.source_id}) {f.claim} — Evidence: {f.evidence}"
            for f in findings
            if f.source_id in index_map
        )
        or "No verified external findings were collected."
    )

    limitations: list[str] = []
    if budget.budget_exhausted and budget.stop_reason:
        limitations.append(f"Research stopped early due to budget/time limit: {budget.stop_reason}")
    if state.get("gaps"):
        limitations.append("Remaining open gaps: " + "; ".join(state["gaps"]))
    if quality_summary.diversity_warning:
        limitations.append(quality_summary.diversity_warning)
    verification = state.get("verification")
    if verification and verification.needs_rewrite:
        bad_claims = [
            f"- [{item.verdict}] {item.claim} ({item.note})"
            for item in verification.items
            if item.verdict != "supported"
        ]
        if bad_claims:
            limitations.append(
                "Verification audit — remove or rewrite these unsupported/contradictory claims:\n"
                + "\n".join(bad_claims)
            )

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt = load_prompt("write").format(
        today=today,
        language=brief.language,
        brief_json=brief.model_dump_json(indent=2),
        findings_text=findings_text[:20000],
        sources_text=sources_text or "None",
        limitations="\n".join(limitations) if limitations else "None",
    )

    model = await aget_chat_model("strong", settings=settings, override_model=model_override)
    response = await model.ainvoke([HumanMessage(content=prompt)], config=config)
    draft_md = str(response.content).strip()

    if "## sources" not in draft_md.lower() and sources_text:
        clean_sources = "\n".join(
            f"[{index_map[sid]}] {sources[sid].title or sources[sid].url} - {sources[sid].url}"
            for sid in sorted(index_map.keys(), key=lambda k: index_map[k])
        )
        draft_md = f"{draft_md}\n\n## Sources\n{clean_sources}"

    report = Report(
        title=brief.title,
        markdown=draft_md,
        cited_source_ids=list(index_map.keys()),
        language=brief.language,
        limitations=limitations,
    )
    logger.info("draft_written", chars=len(draft_md), sources=len(sources))
    return {"draft": draft_md, "report": report}


def make_write_node(model_override: BaseChatModel | None = None) -> Any:
    """Create a `write` node bound to an optional test model override."""

    async def _node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        return await write_node(state, config, model_override=model_override)

    return _node
