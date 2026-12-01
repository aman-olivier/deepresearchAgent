"""Unit tests for v0 metrics, cost estimation, and Baseline B key patching."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig

from evals.baseline_b import _ensure_odr_loaded
from evals.metrics import TokenCostCallbackHandler, estimate_cost_usd


def test_estimate_cost_usd() -> None:
    """Verify DeepSeek cost estimation math."""
    cost = estimate_cost_usd(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == 1.37


def test_token_cost_callback_handler_accumulates_usage() -> None:
    """Verify callback accumulates input/output tokens and call counts."""
    cb = TokenCostCallbackHandler()
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    )
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]))
    cb.on_tool_start({"name": "web_search"}, "query")
    assert cb.llm_calls == 1
    assert cb.tool_calls == 1
    assert cb.input_tokens == 120
    assert cb.output_tokens == 30


def test_baseline_b_patches_deepseek_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Baseline B resolves DEEPSEEK_API_KEY for deepseek:* model names."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    _ensure_odr_loaded()
    import open_deep_research.utils as odr_utils  # type: ignore[import-not-found]

    cfg: RunnableConfig = {}
    assert odr_utils.get_api_key_for_model("deepseek:deepseek-chat", cfg) == "sk-test-deepseek"
