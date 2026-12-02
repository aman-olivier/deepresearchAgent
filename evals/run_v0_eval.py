"""Runner for the v0 evaluation dataset comparing Baseline A vs Baseline B (T0.3)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evals.baseline_a import BaselineRunResult, build_baseline_a_agent, run_baseline_a_question
from evals.baseline_b import run_baseline_b_question
from evals.metrics import TokenCostCallbackHandler, estimate_cost_usd, judge_answer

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


def _summarize_runs(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"name": name, "total": 0}
    succeeded = sum(1 for r in rows if r["error"] is None and r["checks"]["non_empty"])
    citations_ok = sum(1 for r in rows if r["checks"]["citations_ok"])
    judged = [r["judge"] for r in rows if r.get("judge") is not None]
    avg_groundedness = (
        round(sum(j["groundedness_score"] for j in judged) / len(judged), 3) if judged else None
    )
    avg_completeness = (
        round(sum(j["completeness_score"] for j in judged) / len(judged), 3) if judged else None
    )
    judge_pass_rate = (
        round(sum(1 for j in judged if j["passed"]) / len(judged), 3) if judged else None
    )
    total_cost = round(sum(r["estimated_cost_usd"] for r in rows), 5)
    avg_latency = round(sum(r["latency_seconds"] for r in rows) / total, 3)
    return {
        "name": name,
        "total": total,
        "succeeded": succeeded,
        "citations_passed": citations_ok,
        "avg_groundedness": avg_groundedness,
        "avg_completeness": avg_completeness,
        "judge_pass_rate": judge_pass_rate,
        "total_cost_usd": total_cost,
        "avg_cost_usd": round(total_cost / total, 5),
        "avg_latency_seconds": avg_latency,
        "results": rows,
    }


def _record_row(
    item: dict[str, Any],
    res: BaselineRunResult,
    use_judge: bool,
    model: str | None,
) -> dict[str, Any]:
    checks = deterministic_checks(item, res.answer)
    verdict_dict: dict[str, Any] | None = None
    if use_judge:
        verdict = judge_answer(item, res.answer, model_name=model)
        verdict_dict = verdict.model_dump()
    return {
        "id": res.question_id,
        "category": item["category"],
        "language": item["language"],
        "latency_seconds": res.latency_seconds,
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "estimated_cost_usd": estimate_cost_usd(res.input_tokens, res.output_tokens),
        "error": res.error,
        "checks": checks,
        "judge": verdict_dict,
        "answer_preview": res.answer[:400],
        "answer": res.answer,
    }


def evaluate_baseline_a(
    dataset: list[dict[str, Any]],
    model: str | None = None,
    use_judge: bool = True,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run Baseline A on the selected dataset with per-question checkpointing."""
    agent = build_baseline_a_agent(model=model)
    rows: list[dict[str, Any]] = []
    for item in dataset:
        res = run_baseline_a_question(
            agent=agent, question_id=item["id"], question=item["question"]
        )
        rows.append(_record_row(item, res, use_judge=use_judge, model=model))
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(
                json.dumps(
                    {"baseline_a": _summarize_runs("baseline_a", rows)},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    return _summarize_runs("baseline_a", rows)


async def evaluate_baseline_b(
    dataset: list[dict[str, Any]],
    model: str | None = None,
    use_judge: bool = True,
    concurrency: int = 2,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run Baseline B (Open Deep Research) on the selected dataset with bounded concurrency."""
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    rows: list[dict[str, Any]] = []

    async def _run_one(item: dict[str, Any]) -> None:
        async with sem:
            res, _, _ = await run_baseline_b_question(
                question_id=item["id"],
                question=item["question"],
                model_name=model,
            )
            row = _record_row(item, res, use_judge=use_judge, model=model)
            async with lock:
                rows.append(row)
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint_path.write_text(
                        json.dumps(
                            {"baseline_b": _summarize_runs("baseline_b", rows)},
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )

    await asyncio.gather(*(_run_one(item) for item in dataset))
    rows.sort(key=lambda r: r["id"])
    return _summarize_runs("baseline_b", rows)


async def evaluate_dra(
    dataset: list[dict[str, Any]],
    model: str | None = None,
    use_judge: bool = True,
    concurrency: int = 2,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run the hybrid DRA workflow (`dra.graph`) on the dataset."""
    import time

    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import MemorySaver

    from dra.graph import build_graph
    from dra.observability.tracing import build_trace_config

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    rows: list[dict[str, Any]] = []
    dra_graph = build_graph(checkpointer=MemorySaver())

    async def _run_one(item: dict[str, Any]) -> None:
        async with sem:
            cb = TokenCostCallbackHandler()
            configurable: dict[str, Any] = {
                "max_parallel_researchers": 3,
                "max_supervisor_iterations": 2,
                "max_gap_loops": 1,
                "max_tool_calls_per_researcher": 6,
            }
            if model:
                configurable["model_strong"] = model
                configurable["model_medium"] = model
                configurable["model_economy"] = model
            cfg = build_trace_config(
                run_id=f"eval-{item['id']}",
                thread_id=f"eval-dra-{item['id']}",
                extra_tags=["eval-v0", "hybrid-dra"],
                extra_metadata={"question_id": item["id"]},
                configurable=configurable,
            )
            cfg["callbacks"] = [cb]
            start = time.perf_counter()
            answer = ""
            error: str | None = None
            try:
                out = await asyncio.wait_for(
                    dra_graph.ainvoke(
                        {"messages": [HumanMessage(content=item["question"])]}, config=cfg
                    ),
                    timeout=300.0,
                )
                if out.get("report") is not None:
                    answer = str(out["report"].markdown)
                elif out.get("messages"):
                    answer = str(out["messages"][-1].content)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            elapsed = time.perf_counter() - start
            res = BaselineRunResult(
                question_id=item["id"],
                answer=answer,
                latency_seconds=round(elapsed, 3),
                input_tokens=cb.input_tokens,
                output_tokens=cb.output_tokens,
                error=error,
            )
            row = _record_row(item, res, use_judge=use_judge, model=model)
            async with lock:
                rows.append(row)
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint_path.write_text(
                        json.dumps(
                            {"dra": _summarize_runs("dra", rows)},
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )

    await asyncio.gather(*(_run_one(item) for item in dataset))
    rows.sort(key=lambda r: r["id"])
    return _summarize_runs("dra", rows)


def main() -> None:
    """CLI entrypoint to run T0.3 baselines or hybrid DRA on the v0 dataset."""
    load_dotenv(override=True)
    parser = argparse.ArgumentParser(description="Run T0.3 baselines or hybrid DRA on v0 dataset.")
    parser.add_argument("--baseline", choices=["a", "b", "both", "dra"], default="both")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions.")
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated list of question IDs to run (e.g. v0-01,v0-05).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override model string.")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-a-judge.")
    parser.add_argument("--output", type=Path, default=None, help="Save JSON summary to file.")
    args = parser.parse_args()

    dataset = load_v0_dataset()
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        dataset = [item for item in dataset if item["id"] in wanted]
    if args.limit is not None:
        dataset = dataset[: args.limit]

    use_judge = not args.no_judge
    report: dict[str, Any] = {}
    if args.baseline in ("a", "both"):
        report["baseline_a"] = evaluate_baseline_a(
            dataset, model=args.model, use_judge=use_judge, checkpoint_path=args.output
        )
    if args.baseline in ("b", "both"):
        report["baseline_b"] = asyncio.run(
            evaluate_baseline_b(
                dataset, model=args.model, use_judge=use_judge, checkpoint_path=args.output
            )
        )
    if args.baseline == "dra":
        report["dra"] = asyncio.run(
            evaluate_dra(
                dataset, model=args.model, use_judge=use_judge, checkpoint_path=args.output
            )
        )

    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
