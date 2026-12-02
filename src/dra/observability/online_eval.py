"""Online traffic-sampled quality evaluator (T8.1)."""

from __future__ import annotations

import random
from typing import Any

from evals.evaluators import evaluate_deterministic


def should_sample_run(sample_rate: float = 0.1, *, rng: random.Random | None = None) -> bool:
    """Return True with probability `sample_rate` for online evaluation."""
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    generator = rng or random
    return generator.random() < sample_rate


def evaluate_online_sample(
    *,
    run_id: str,
    question: str,
    category: str,
    language: str,
    answer: str,
    sample_rate: float = 0.1,
    rng: random.Random | None = None,
) -> dict[str, Any] | None:
    """Evaluate a sampled production run deterministically without blocking the user response."""
    if not should_sample_run(sample_rate, rng=rng):
        return None
    det = evaluate_deterministic(
        {"id": run_id, "category": category, "language": language, "question": question},
        answer,
    )
    return {"run_id": run_id, "sampled": True, **det}
