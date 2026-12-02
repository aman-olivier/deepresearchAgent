"""Tests for the v0 evaluation dataset and deterministic checks (T0.2)."""

from pathlib import Path

from evals.run_v0_eval import deterministic_checks, load_v0_dataset


def test_v0_dataset_structure_and_categories() -> None:
    """Verify the v0 dataset contains 20 valid items across all 6 required categories."""
    dataset = load_v0_dataset(Path("evals/datasets/v0_questions.json"))
    assert len(dataset) == 20

    categories = {item["category"] for item in dataset}
    assert categories == {
        "factuel_multi_sources",
        "comparatif",
        "actualite_recente",
        "academique",
        "sans_reponse",
        "ambigue",
    }

    languages = {item["language"] for item in dataset}
    assert languages == {"fr", "en"}

    ids = [item["id"] for item in dataset]
    assert len(set(ids)) == 20
    for item in dataset:
        assert item["question"].strip()
        assert item["expected_behavior"].strip()
        assert isinstance(item["must_cover"], list) and len(item["must_cover"]) >= 2


def test_deterministic_checks_citations_and_clarification() -> None:
    """Verify deterministic citation and clarification rules."""
    factual = {"category": "factuel_multi_sources"}
    assert deterministic_checks(
        factual, "Claim supported [1].\n\n## Sources\n[1] Doc - https://a.b"
    )["citations_ok"]
    assert not deterministic_checks(factual, "Unsourced answer without list.")["citations_ok"]

    ambiguous = {"category": "ambigue"}
    assert deterministic_checks(ambiguous, "Pouvez-vous préciser le cas d'usage cible ?")[
        "single_clarification_question"
    ]
    assert not deterministic_checks(ambiguous, "Q1? Q2? Q3?")["single_clarification_question"]
