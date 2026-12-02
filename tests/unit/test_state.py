"""Unit tests for graph state schemas and reducers (T2.1)."""

from __future__ import annotations

from dra.state import (
    BudgetState,
    ClarificationDecision,
    Finding,
    Report,
    ResearchBrief,
    ResearchPlan,
    ResearchTask,
    Source,
    merge_budget,
    merge_sources,
)


def test_state_schemas_validation() -> None:
    """Verify core Pydantic schemas instantiate and validate cleanly."""
    clar = ClarificationDecision(
        need_clarification=True,
        detected_language="fr",
        question="Quel est l'horizon temporel visé ?",
    )
    assert clar.need_clarification is True
    assert clar.detected_language == "fr"

    brief = ResearchBrief(
        title="DuckDB vs Polars",
        core_question="Compare DuckDB and Polars.",
        sub_questions=["Memory usage", "Parquet pushdown"],
    )
    plan = ResearchPlan(
        tasks=[ResearchTask(task_id="task-1", topic="Memory usage", queries=["duckdb memory"])],
        rationale="Direct comparison",
    )
    finding = Finding(
        claim="DuckDB spills to disk automatically.",
        evidence="Official docs describe out-of-core execution.",
        source_id="S1",
    )
    report = Report(
        title=brief.title,
        markdown="# Report\n\nFact [1].\n\n## Sources\n[1] DuckDB - https://duckdb.org",
        cited_source_ids=["S1"],
    )
    assert len(plan.tasks) == 1
    assert finding.source_id == "S1"
    assert report.cited_source_ids == ["S1"]


def test_merge_sources_prefers_higher_reliability() -> None:
    """Verify `merge_sources` keeps the higher-reliability source metadata."""
    s_low = Source(source_id="S1", url="https://a.example", reliability_score=0.4)
    s_high = Source(
        source_id="S1",
        url="https://a.example",
        title="Official",
        reliability_score=0.9,
        source_type="official",
    )
    s_two = Source(source_id="S2", url="https://b.example", reliability_score=0.7)

    merged = merge_sources({"S1": s_low}, {"S1": s_high, "S2": s_two})
    assert set(merged.keys()) == {"S1", "S2"}
    assert merged["S1"].reliability_score == 0.9
    assert merged["S1"].title == "Official"


def test_merge_budget_takes_monotonic_max() -> None:
    """Verify `merge_budget` accumulates maxima and sticky alert/exhausted flags."""
    b1 = BudgetState(input_tokens=100, output_tokens=20, estimated_cost_usd=0.01)
    b2 = BudgetState(
        input_tokens=250,
        output_tokens=15,
        estimated_cost_usd=0.03,
        budget_alert_triggered=True,
    )
    merged = merge_budget(b1, b2)
    assert merged.input_tokens == 250
    assert merged.output_tokens == 20
    assert merged.estimated_cost_usd == 0.03
    assert merged.budget_alert_triggered is True
