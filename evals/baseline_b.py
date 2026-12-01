"""Baseline B (T0.3): Open Deep Research runner adapted for DeepSeek + Tavily."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from evals.baseline_a import BaselineRunResult
from evals.metrics import TokenCostCallbackHandler

ODR_SRC = Path(__file__).resolve().parent.parent / "baselines" / "open_deep_research" / "src"


def _ensure_odr_loaded() -> Any:
    """Import Open Deep Research and patch API-key lookup for DeepSeek."""
    if str(ODR_SRC) not in sys.path:
        sys.path.insert(0, str(ODR_SRC))

    import open_deep_research.deep_researcher as dr  # type: ignore[import-not-found]
    import open_deep_research.utils as odr_utils  # type: ignore[import-not-found]

    orig_get_key = odr_utils.get_api_key_for_model

    def patched_get_api_key(model_name: str, config: RunnableConfig) -> str | None:
        if model_name.lower().startswith("deepseek:"):
            return os.getenv("DEEPSEEK_API_KEY")
        return orig_get_key(model_name, config)

    odr_utils.get_api_key_for_model = patched_get_api_key
    dr.get_api_key_for_model = patched_get_api_key
    return dr.deep_researcher


async def run_baseline_b_question(
    question_id: str,
    question: str,
    model_name: str | None = None,
    timeout_seconds: float = 300.0,
) -> tuple[BaselineRunResult, int, int]:
    """Run Open Deep Research on a single question and return metrics + call counts."""
    import asyncio

    graph = _ensure_odr_loaded()
    model = model_name or os.getenv("DRA_MODEL_STRONG", "deepseek:deepseek-chat")
    cb = TokenCostCallbackHandler()

    config: RunnableConfig = {
        "callbacks": [cb],
        "configurable": {
            "allow_clarification": True,
            "search_api": "tavily",
            "max_concurrent_research_units": 2,
            "max_researcher_iterations": 2,
            "max_react_tool_calls": 4,
            "max_content_length": 15000,
            "summarization_model": model,
            "research_model": model,
            "compression_model": model,
            "final_report_model": model,
        },
        "tags": ["baseline-b", "open-deep-research", "t0.3"],
        "metadata": {"question_id": question_id},
    }

    start = time.perf_counter()
    try:
        output = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage(content=question)]}, config=config),
            timeout=timeout_seconds,
        )
        elapsed = time.perf_counter() - start
        answer = str(output.get("final_report") or "")
        if not answer:
            for msg in reversed(output.get("messages", [])):
                if isinstance(msg, AIMessage) and msg.content:
                    answer = str(msg.content)
                    break
        return (
            BaselineRunResult(
                question_id=question_id,
                answer=answer,
                latency_seconds=round(elapsed, 3),
                input_tokens=cb.input_tokens,
                output_tokens=cb.output_tokens,
            ),
            cb.llm_calls,
            cb.tool_calls,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - start
        return (
            BaselineRunResult(
                question_id=question_id,
                answer="",
                latency_seconds=round(elapsed, 3),
                input_tokens=cb.input_tokens,
                output_tokens=cb.output_tokens,
                error=f"{type(exc).__name__}: {exc}",
            ),
            cb.llm_calls,
            cb.tool_calls,
        )
