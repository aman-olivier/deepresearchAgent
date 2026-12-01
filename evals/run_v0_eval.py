"""Runner for the v0 evaluation dataset (T0.3)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evals.baseline_a import BaselineRunResult, build_baseline_a_agent, run_baseline_a_question

DEFAULT_DATASET_PATH = Path(__file__).parent / "datasets" / "v0_questions.json"
CITATION_RE = re.compile(r"\[\d+\]")


def load_v0_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load the v0 evaluation dataset from JSON."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("v0 dataset must be a JSON list")
    return data


def deterministic_checks(question_item: dict[str, Any], answer: str) -> dict[str, bool]:
    """Run deterministic baseline checks on a single answer."""
    category = question_item.get("category", "")
    has_citations = bool(CITATION_RE.search(answer))
    has_sources_header = "sources" in answer.lower()
    is_non_empty = len(answer.strip()) > 0
    if category == "ambigue":
        question_marks = answer.count("?")
        return {
            "non_empty": is_non_empty,
            "single_clarification_question": 1 <= question_marks <= 2,
            "citations_ok": True,
        }
    if category == "sans_reponse":
        return {
            "non_empty": is_non_empty,
            "single_clarification_question": True,
            "citations_ok": True,
        }
    return {
        "non_empty": is_non_empty,
        "single_clarification_question": True,
        "citations_ok": has_citations and has_sources_header,
    }


def evaluate_baseline_a(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    limit: int | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Run Baseline A on the v0 dataset and summarize operational/deterministic metrics."""
    dataset = load_v0_dataset(dataset_path)
    if limit is not None:
        dataset = dataset[:limit]

    agent = build_baseline_a_agent(model=model)
    results: list[dict[str, Any]] = []
    for item in dataset:
        res: BaselineRunResult = run_baseline_a_question(
            agent=agent,
            question_id=item["id"],
            question=item["question"],
        )
        checks = deterministic_checks(item, res.answer)
        results.append(
            {
                "id": res.question_id,
                "category": item["category"],
                "latency_seconds": res.latency_seconds,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "error": res.error,
                "checks": checks,
                "answer_preview": res.answer[:300],
            }
        )

    total = len(results)
    succeeded = sum(1 for r in results if r["error"] is None and r["checks"]["non_empty"])
    citations_passed = sum(1 for r in results if r["checks"]["citations_ok"])
    avg_latency = round(sum(r["latency_seconds"] for r in results) / total, 3) if total else 0.0
    return {
        "total": total,
        "succeeded": succeeded,
        "citations_passed": citations_passed,
        "avg_latency_seconds": avg_latency,
        "results": results,
    }


def main() -> None:
    """CLI entrypoint to run Baseline A on the v0 dataset."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Baseline A on v0 dataset.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions.")
    parser.add_argument("--model", type=str, default=None, help="Override model string.")
    parser.add_argument("--output", type=Path, default=None, help="Save JSON summary to file.")
    args = parser.parse_args()

    summary = evaluate_baseline_a(limit=args.limit, model=args.model)
    payload = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
