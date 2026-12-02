"""Unit tests for server auth, migration script, and production SLO monitoring (Phase 6)."""

from __future__ import annotations

import pytest
from langgraph_sdk import Auth

from dra.observability.monitoring import RunTelemetry, evaluate_production_slos
from dra.scripts.migrate import run_migrations
from dra.security.server_auth import authenticate


async def test_server_auth_hook_allows_dev_and_rejects_invalid_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LangGraph Server auth hook enforces credentials when `DRA_API_AUTH_ENABLED=true`."""
    from dra.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("DRA_API_AUTH_ENABLED", "false")
    user = await authenticate(authorization=None, headers=None)
    assert user["identity"] == "anonymous-dev"

    get_settings.cache_clear()
    monkeypatch.setenv("DRA_API_AUTH_ENABLED", "true")
    monkeypatch.setenv("DRA_API_KEY", "secret-token-xyz")
    user_ok = await authenticate(
        authorization=None,
        headers={b"x-api-key": b"secret-token-xyz"},
    )
    assert user_ok["identity"] == "api-key-client"

    with pytest.raises(Auth.exceptions.HTTPException):
        await authenticate(authorization=None, headers={b"x-api-key": b"wrong"})
    get_settings.cache_clear()


async def test_migrate_skips_in_langsmith_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify migration script exits 0 cleanly in LangSmith Deployment mode."""
    monkeypatch.setenv("DRA_DEPLOYMENT_MODE", "langsmith")
    code = await run_migrations()
    assert code == 0


def test_evaluate_production_slos_triggers_expected_alerts() -> None:
    """Verify SLO evaluator aggregates costs and raises budget/error/latency/drift alerts."""
    runs = [
        RunTelemetry(
            run_id="r1",
            user_id="u1",
            latency_seconds=1500.0,
            cost_usd=2.6,
            input_tokens=100_000,
            output_tokens=10_000,
            succeeded=True,
            groundedness_score=0.82,
        ),
        RunTelemetry(
            run_id="r2",
            user_id="u1",
            latency_seconds=100.0,
            cost_usd=0.2,
            input_tokens=10_000,
            output_tokens=1_000,
            succeeded=False,
            groundedness_score=0.85,
        ),
    ]
    snap = evaluate_production_slos(runs)
    codes = {a.code for a in snap.alerts}
    assert {"BUDGET_80_PCT", "HIGH_ERROR_RATE", "LATENCY_P95_BREACH", "QUALITY_DRIFT"} == codes
    assert snap.cost_by_user["u1"] == 2.8
