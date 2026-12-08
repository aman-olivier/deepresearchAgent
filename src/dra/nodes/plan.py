"""Plan node: decomposes the `ResearchBrief` into parallel `ResearchTask` items (T2.2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from dra.config import Settings
from dra.observability.logging import get_logger
from dra.prompts import load_prompt
from dra.providers.knowledge_base import abuild_internal_context_hint
from dra.providers.models import aget_chat_model, invoke_structured
from dra.state import ResearchBrief, ResearchPlan, ResearchState


async def plan_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Create a bounded `ResearchPlan` and optionally pause for human approval."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.nodes.plan")
    brief = state.get("brief")
    if brief is None:
        brief = ResearchBrief(title="Research", core_question="Answer the user's question.")

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt = load_prompt("plan").format(
        today=today,
        max_tasks=settings.max_parallel_researchers,
        brief_json=brief.model_dump_json(indent=2),
    )
    prompt += await abuild_internal_context_hint(settings)

    model = await aget_chat_model("strong", settings=settings, override_model=model_override)
    plan = await invoke_structured(
        model,
        ResearchPlan,
        [HumanMessage(content=prompt)],
        max_retries=settings.max_structured_output_retries,
        config=config,
    )

    # Enforce hard bound on parallel researchers
    if len(plan.tasks) > settings.max_parallel_researchers:
        plan = plan.model_copy(update={"tasks": plan.tasks[: settings.max_parallel_researchers]})

    logger.info("plan_created", task_count=len(plan.tasks), academic=plan.requires_academic_search)

    if settings.require_plan_approval:
        decision = interrupt(
            {
                "type": "plan_approval",
                "title": brief.title,
                "tasks": [t.model_dump() for t in plan.tasks],
                "rationale": plan.rationale,
            }
        )
        if isinstance(decision, dict) and decision.get("approved") is False:
            feedback = str(decision.get("feedback", "")).strip()
            if feedback:
                brief = brief.model_copy(
                    update={"constraints": [*brief.constraints, f"User feedback: {feedback}"]}
                )
        elif isinstance(decision, dict) and isinstance(decision.get("tasks"), list):
            plan = ResearchPlan.model_validate({**plan.model_dump(), "tasks": decision["tasks"]})

    return {"brief": brief, "plan": plan, "iteration": 0, "rewrite_count": 0}


def make_plan_node(model_override: BaseChatModel | None = None) -> Any:
    """Create a `plan` node bound to an optional test model override."""

    async def _node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        return await plan_node(state, config, model_override=model_override)

    return _node
