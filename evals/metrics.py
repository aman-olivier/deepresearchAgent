"""Operational metrics callback and LLM-as-a-judge evaluator for v0 (T0.3)."""

from __future__ import annotations

import os
import threading
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from pydantic import BaseModel, Field

# Conservative pricing for deepseek-chat (USD per 1M tokens)
DEEPSEEK_INPUT_USD_PER_M = 0.27
DEEPSEEK_OUTPUT_USD_PER_M = 1.10


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate LLM cost in USD using DeepSeek standard rates."""
    cost = (input_tokens / 1_000_000) * DEEPSEEK_INPUT_USD_PER_M + (
        output_tokens / 1_000_000
    ) * DEEPSEEK_OUTPUT_USD_PER_M
    return round(cost, 6)


class TokenCostCallbackHandler(BaseCallbackHandler):
    """Thread-safe callback handler tracking tokens and call counts across nested agents."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_calls = 0
        self.tool_calls = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        in_tok = 0
        out_tok = 0
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(usage, dict):
                    in_tok += int(usage.get("input_tokens", 0))
                    out_tok += int(usage.get("output_tokens", 0))
        if in_tok == 0 and out_tok == 0 and isinstance(response.llm_output, dict):
            tu = response.llm_output.get("token_usage") or response.llm_output.get("usage") or {}
            in_tok = int(tu.get("prompt_tokens", 0) or tu.get("input_tokens", 0))
            out_tok = int(tu.get("completion_tokens", 0) or tu.get("output_tokens", 0))
        with self._lock:
            self.llm_calls += 1
            self.input_tokens += in_tok
            self.output_tokens += out_tok

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        with self._lock:
            self.tool_calls += 1


class JudgeVerdict(BaseModel):
    """Structured verdict produced by the LLM-as-a-judge for a v0 question."""

    groundedness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of factual claims clearly backed by cited sources or honest refusal.",
    )
    completeness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Coverage of expected_behavior and must_cover points.",
    )
    language_match: bool = Field(
        description="True if the response is written in the same language as the question."
    )
    passed: bool = Field(
        description="True if overall quality meets the success criteria for this category."
    )
    rationale: str = Field(default="", description="Concise justification (1-2 sentences).")


JUDGE_PROMPT = """\
You are a strict evaluation judge for a Deep Research Agent.
Evaluate the agent's answer against the question, category, expected behavior, and required items.

Category: {category}
Expected language: {language}
Question: {question}
Expected behavior: {expected_behavior}
Must cover: {must_cover}

Agent answer:
<answer>
{answer}
</answer>

Scoring rules:
- For `sans_reponse`: `groundedness_score` is 1.0 and `passed` is True ONLY if the agent
  honestly states that reliable/audited data is unavailable without inventing numbers or specs.
- For `ambigue`: `passed` is True if the agent asks at most 1 concise clarifying question or
  explicitly scopes assumptions cleanly.
- For all other categories: `groundedness_score` estimates the proportion of factual claims
  supported by cited sources `[n]` and a Sources list with URLs. `passed` requires
  `groundedness_score >= 0.85`, `completeness_score >= 0.7`, and `language_match == True`.
"""


def judge_answer(
    question_item: dict[str, Any],
    answer: str,
    model_name: str | None = None,
) -> JudgeVerdict:
    """Evaluate a single answer with a structured-output LLM judge."""
    if not answer.strip():
        return JudgeVerdict(
            groundedness_score=0.0,
            completeness_score=0.0,
            language_match=False,
            passed=False,
            rationale="Empty answer or execution error.",
        )

    resolved = model_name or os.getenv("DRA_MODEL_STRONG", "deepseek:deepseek-chat")
    llm = (
        init_chat_model(resolved, temperature=0)
        .with_structured_output(JudgeVerdict)
        .with_retry(stop_after_attempt=3)
    )
    trimmed_answer = (
        answer
        if len(answer) <= 18000
        else f"{answer[:11000]}\n\n...[middle omitted]...\n\n{answer[-7000:]}"
    )
    prompt = JUDGE_PROMPT.format(
        category=question_item["category"],
        language=question_item["language"],
        question=question_item["question"],
        expected_behavior=question_item["expected_behavior"],
        must_cover=", ".join(question_item.get("must_cover", [])),
        answer=trimmed_answer,
    )
    try:
        result = llm.invoke(prompt)
        if isinstance(result, JudgeVerdict):
            return result
        return JudgeVerdict.model_validate(result)
    except Exception as exc:  # noqa: BLE001
        return JudgeVerdict(
            groundedness_score=0.0,
            completeness_score=0.0,
            language_match=False,
            passed=False,
            rationale=f"Judge parsing error: {type(exc).__name__}: {exc}",
        )
