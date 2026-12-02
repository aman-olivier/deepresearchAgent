"""Production SLO aggregation and alert evaluation (T6.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(slots=True)
class RunTelemetry:
    """Operational telemetry snapshot for a completed or failed run."""

    run_id: str
    user_id: str
    latency_seconds: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    succeeded: bool
    groundedness_score: float | None = None


class Alert(BaseModel):
    """Operational alert triggered by SLO or budget breach."""

    severity: Literal["warning", "critical"]
    code: str
    message: str


class ProductionMetricsSnapshot(BaseModel):
    """Aggregated production metrics over a run window."""

    total_runs: int
    error_rate: float
    p95_latency_seconds: float
    total_cost_usd: float
    avg_cost_usd: float
    total_tokens: int
    avg_groundedness: float | None = None
    cost_by_user: dict[str, float] = Field(default_factory=dict)
    alerts: list[Alert] = Field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def evaluate_production_slos(
    runs: list[RunTelemetry],
    *,
    max_cost_per_run_usd: float = 3.0,
    budget_alert_ratio: float = 0.8,
    max_error_rate: float = 0.02,
    max_p95_latency_seconds: float = 1200.0,
    min_groundedness: float = 0.9,
) -> ProductionMetricsSnapshot:
    """Compute production SLO metrics and emit budget, error, latency, and drift alerts."""
    if not runs:
        return ProductionMetricsSnapshot(
            total_runs=0,
            error_rate=0.0,
            p95_latency_seconds=0.0,
            total_cost_usd=0.0,
            avg_cost_usd=0.0,
            total_tokens=0,
        )

    total = len(runs)
    failures = sum(1 for r in runs if not r.succeeded)
    error_rate = round(failures / total, 4)
    p95_lat = _percentile([r.latency_seconds for r in runs], 95.0)
    total_cost = round(sum(r.cost_usd for r in runs), 5)
    avg_cost = round(total_cost / total, 5)
    total_tokens = sum(r.input_tokens + r.output_tokens for r in runs)

    cost_by_user: dict[str, float] = {}
    for r in runs:
        cost_by_user[r.user_id] = round(cost_by_user.get(r.user_id, 0.0) + r.cost_usd, 5)

    scored = [r.groundedness_score for r in runs if r.groundedness_score is not None]
    avg_ground = round(sum(scored) / len(scored), 3) if scored else None

    alerts: list[Alert] = []
    budget_warn = max_cost_per_run_usd * budget_alert_ratio
    if any(r.cost_usd >= budget_warn for r in runs):
        alerts.append(
            Alert(
                severity="warning",
                code="BUDGET_80_PCT",
                message=(f"Run exceeded {budget_alert_ratio:.0%} of ${max_cost_per_run_usd:.2f}."),
            )
        )
    if error_rate > max_error_rate:
        alerts.append(
            Alert(
                severity="critical",
                code="HIGH_ERROR_RATE",
                message=f"Error rate {error_rate:.2%} exceeded threshold {max_error_rate:.2%}.",
            )
        )
    if p95_lat > max_p95_latency_seconds:
        alerts.append(
            Alert(
                severity="warning",
                code="LATENCY_P95_BREACH",
                message=f"p95 latency {p95_lat}s exceeded {max_p95_latency_seconds}s.",
            )
        )
    if avg_ground is not None and avg_ground < min_groundedness:
        alerts.append(
            Alert(
                severity="critical",
                code="QUALITY_DRIFT",
                message=f"Average groundedness {avg_ground:.3f} fell below {min_groundedness:.2f}.",
            )
        )

    return ProductionMetricsSnapshot(
        total_runs=total,
        error_rate=error_rate,
        p95_latency_seconds=p95_lat,
        total_cost_usd=total_cost,
        avg_cost_usd=avg_cost,
        total_tokens=total_tokens,
        avg_groundedness=avg_ground,
        cost_by_user=cost_by_user,
        alerts=alerts,
    )
