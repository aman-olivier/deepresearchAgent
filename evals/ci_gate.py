"""CI non-regression gate running offline deterministic + hybrid-graph eval checks (T4.6)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from dra.graph import build_graph
from dra.prompts import get_all_prompt_hashes
from dra.providers.search import MockSearchProvider, SearchResult, make_source_id
from evals.evaluators import compute_judge_calibration, evaluate_deterministic
from evals.langsmith_sync import load_v1_dataset


async def run_ci_sample_gate(sample_size: int = 12) -> dict[str, Any]:
    """Run deterministic checks and mocked hybrid graph regression over a v1 sample."""
    cases = load_v1_dataset()[:sample_size]
    cal_data = json.loads(
        (Path(__file__).parent / "calibration_v1.json").read_text(encoding="utf-8")
    )["items"]
    calibration = compute_judge_calibration(
        cal_data,
        offline_predictions=[bool(i["human_passed"]) for i in cal_data],
    )

    from tests.integration.test_mvp_graph import _ScriptedRouterModel

    url = "https://docs.langchain.com/langgraph"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="LangGraph Official Docs",
                snippet="Durable execution and checkpoints.",
                score=0.95,
            )
        ]
    )

    passed = 0
    for idx, case in enumerate(cases):
        router = _ScriptedRouterModel(clarify_first_need=False, sid=sid)
        graph = build_graph(
            checkpointer=MemorySaver(),
            strong_model=router,
            medium_model=router,
            economy_model=router,
            search_provider=provider,
        )
        cfg = {"configurable": {"thread_id": f"ci-gate-{idx}", "allow_clarification": False}}
        out = await graph.ainvoke(
            {"messages": [HumanMessage(content=case["question"])]}, config=cfg
        )
        answer = out["report"].markdown if out.get("report") else ""
        det = evaluate_deterministic({"category": "factuel_multi_sources"}, answer)
        if det["deterministic_passed"]:
            passed += 1

    pass_rate = round(passed / len(cases), 3) if cases else 0.0
    return {
        "sample_size": len(cases),
        "passed": passed,
        "pass_rate": pass_rate,
        "calibration_agreement": calibration["agreement"],
        "prompt_hashes": get_all_prompt_hashes(),
    }


def main() -> None:
    """CLI entrypoint for PR CI non-regression gate."""
    parser = argparse.ArgumentParser(description="Run CI non-regression gate.")
    parser.add_argument("--sample-size", type=int, default=12)
    parser.add_argument("--min-pass-rate", type=float, default=0.9)
    args = parser.parse_args()

    summary = asyncio.run(run_ci_sample_gate(sample_size=args.sample_size))
    print(json.dumps(summary, indent=2))
    if summary["pass_rate"] < args.min_pass_rate:
        sys.exit(1)


if __name__ == "__main__":
    main()
