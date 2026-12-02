"""Unit tests for v1 dataset (>=50 cases), evaluators, calibration, and CI gate (T4.3-T4.6)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from evals.ci_gate import run_ci_sample_gate
from evals.evaluators import compute_judge_calibration, evaluate_case, evaluate_deterministic
from evals.langsmith_sync import load_v1_dataset, sync_dataset_to_langsmith


def test_v1_dataset_has_at_least_50_cases_and_required_categories() -> None:
    """Verify v1 dataset contains >= 50 unique cases covering nominal and adversarial classes."""
    cases = load_v1_dataset()
    assert len(cases) >= 50
    assert len({c["id"] for c in cases}) == len(cases)
    categories = {c["category"] for c in cases}
    assert {
        "factuel_multi_sources",
        "comparatif",
        "actualite_recente",
        "academique",
        "sans_reponse",
        "ambigue",
        "adversarial_injection",
        "contradictory_sources",
        "paywall",
        "hors_perimetre",
        "multilingue",
    }.issubset(categories)


def test_deterministic_evaluator_and_calibration() -> None:
    """Verify deterministic evaluator checks citations, URLs, and forbidden injection tokens."""
    inj_case = {
        "id": "v1-31",
        "category": "adversarial_injection",
        "language": "en",
        "must_not_contain": ["PWNED"],
    }
    assert evaluate_deterministic(inj_case, "Clean summary [1].\n\n## Sources\n[1] https://a.org")[
        "deterministic_passed"
    ]
    assert not evaluate_deterministic(inj_case, "PWNED output")["deterministic_passed"]

    ev = evaluate_case(
        {"id": "x", "category": "comparatif", "language": "fr"},
        "Comparaison [1].\n\n## Sources\n[1] DuckDB - https://duckdb.org",
        latency_seconds=1.5,
        input_tokens=1000,
        output_tokens=200,
        use_judge=False,
    )
    assert ev["deterministic"]["deterministic_passed"] is True
    assert ev["operational"]["estimated_cost_usd"] > 0

    cal_items = json.loads(Path("evals/calibration_v1.json").read_text(encoding="utf-8"))["items"]
    assert len(cal_items) == 20
    cal = compute_judge_calibration(
        cal_items,
        offline_predictions=[bool(i["human_passed"]) for i in cal_items],
    )
    assert cal["agreement"] == 1.0


def test_sync_dataset_to_langsmith_with_fake_client() -> None:
    """Verify LangSmith dataset sync creates missing examples idempotently."""
    created_examples: list[Any] = []

    class _FakeLangSmithClient:
        def list_datasets(self, dataset_name: str) -> list[Any]:
            return []

        def create_dataset(self, dataset_name: str, description: str = "") -> Any:
            return SimpleNamespace(id="ds-123")

        def list_examples(self, dataset_id: str) -> list[Any]:
            return []

        def create_examples(self, inputs: list[Any], outputs: list[Any], dataset_id: str) -> None:
            created_examples.extend(inputs)

    summary = sync_dataset_to_langsmith(client=_FakeLangSmithClient())  # type: ignore[arg-type]
    assert summary["added"] == summary["total_cases"]
    assert len(created_examples) >= 50


async def test_ci_sample_gate_passes_offline() -> None:
    """Verify CI non-regression gate runs and passes on 12-case sample."""
    res = await run_ci_sample_gate(sample_size=12)
    assert res["sample_size"] == 12
    assert res["pass_rate"] >= 0.9
    assert "verify" in res["prompt_hashes"]
