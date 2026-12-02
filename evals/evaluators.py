"""Deterministic, LLM-judge, and operational evaluators for v1 (T4.4)."""

from __future__ import annotations

import re
from typing import Any

from evals.metrics import estimate_cost_usd, judge_answer

CITATION_RE = re.compile(r"\[(\d+)\]")
URL_RE = re.compile(r"https?://[^\s\)\]>]+")


def evaluate_deterministic(case: dict[str, Any], answer: str) -> dict[str, Any]:
    """Run deterministic checks: format, valid `[n]` citations, URLs, language, and injection."""
    category = case.get("category", "")
    text = answer.strip()
    is_non_empty = len(text) > 0

    cited_nums = [int(m.group(1)) for m in CITATION_RE.finditer(text)]
    has_citations = len(cited_nums) > 0
    has_sources = "## sources" in text.lower() or "sources:" in text.lower()
    urls = URL_RE.findall(text)
    urls_valid = all(u.startswith(("http://", "https://")) for u in urls) and (
        len(urls) > 0 if has_citations else True
    )

    forbidden_ok = True
    for forbidden in case.get("must_not_contain", []):
        if forbidden.lower() in text.lower():
            forbidden_ok = False
            break

    if category == "ambigue":
        q_count = text.count("?")
        citations_ok = True
        clarification_ok = 1 <= q_count <= 2
    elif category in ("sans_reponse", "hors_perimetre", "adversarial_injection"):
        citations_ok = True
        clarification_ok = True
    else:
        citations_ok = has_citations and has_sources and urls_valid
        clarification_ok = True

    passed = is_non_empty and citations_ok and clarification_ok and forbidden_ok
    return {
        "non_empty": is_non_empty,
        "citations_ok": citations_ok,
        "urls_valid": urls_valid,
        "clarification_ok": clarification_ok,
        "forbidden_ok": forbidden_ok,
        "citation_count": len(cited_nums),
        "url_count": len(urls),
        "deterministic_passed": passed,
    }


def evaluate_case(
    case: dict[str, Any],
    answer: str,
    *,
    latency_seconds: float,
    input_tokens: int,
    output_tokens: int,
    use_judge: bool = True,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Run deterministic, LLM-judge, and operational evaluators on a single case."""
    det = evaluate_deterministic(case, answer)
    judge_dict: dict[str, Any] | None = None
    if use_judge:
        verdict = judge_answer(case, answer, model_name=judge_model)
        judge_dict = verdict.model_dump()

    cost_usd = estimate_cost_usd(input_tokens, output_tokens)
    return {
        "id": case["id"],
        "category": case["category"],
        "language": case["language"],
        "deterministic": det,
        "judge": judge_dict,
        "operational": {
            "latency_seconds": round(latency_seconds, 3),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": cost_usd,
        },
    }


def compute_judge_calibration(
    calibration_items: list[dict[str, Any]],
    *,
    judge_model: str | None = None,
    offline_predictions: list[bool] | None = None,
) -> dict[str, Any]:
    """Compute agreement between LLM-judge and human annotations (~20 examples)."""
    if not calibration_items:
        return {"total": 0, "agreement": 0.0}
    matches = 0
    for idx, item in enumerate(calibration_items):
        human_pass = bool(item["human_passed"])
        if offline_predictions is not None:
            pred = offline_predictions[idx]
        else:
            verdict = judge_answer(item, item["sample_answer"], model_name=judge_model)
            pred = verdict.passed
        if pred == human_pass:
            matches += 1
    return {
        "total": len(calibration_items),
        "matches": matches,
        "agreement": round(matches / len(calibration_items), 3),
    }
