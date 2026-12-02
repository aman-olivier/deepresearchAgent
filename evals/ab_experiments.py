"""A/B experiment comparison across quality, cost, and latency (T8.2)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class VariantMetrics:
    """Aggregated evaluation metrics for an A/B variant."""

    name: str
    avg_groundedness: float
    avg_cost_usd: float
    avg_latency_seconds: float
    pass_rate: float


def rank_ab_variants(
    variants: list[VariantMetrics],
    *,
    min_groundedness: float = 0.9,
) -> list[dict[str, object]]:
    """Rank A/B variants prioritizing groundedness >= threshold, then cost and latency."""
    scored: list[tuple[tuple[int, float, float, float], VariantMetrics]] = []
    for v in variants:
        meets_bar = 1 if v.avg_groundedness >= min_groundedness else 0
        key = (
            -meets_bar,
            -round(v.avg_groundedness, 4),
            v.avg_cost_usd,
            v.avg_latency_seconds,
        )
        scored.append((key, v))
    scored.sort(key=lambda item: item[0])
    return [
        {
            "rank": idx,
            "name": v.name,
            "meets_quality_bar": v.avg_groundedness >= min_groundedness,
            "avg_groundedness": v.avg_groundedness,
            "avg_cost_usd": v.avg_cost_usd,
            "avg_latency_seconds": v.avg_latency_seconds,
            "pass_rate": v.pass_rate,
        }
        for idx, (_, v) in enumerate(scored, start=1)
    ]
