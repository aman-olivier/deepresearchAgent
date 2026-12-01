"""Unit tests for typed configuration and per-run overrides (T1.2)."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableConfig

from dra.config import Settings, get_settings


def test_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default DeepSeek configuration and environment variable overrides."""
    get_settings.cache_clear()
    monkeypatch.setenv("DRA_MODEL_STRONG", "deepseek:deepseek-chat")
    monkeypatch.setenv("DRA_MAX_COST_USD", "4.5")
    monkeypatch.setenv("DRA_ALLOW_CLARIFICATION", "false")

    settings = Settings()
    assert settings.model_strong == "deepseek:deepseek-chat"
    assert settings.max_cost_usd == 4.5
    assert settings.allow_clarification is False
    assert settings.deployment_mode == "langsmith"
    get_settings.cache_clear()


def test_settings_from_runnable_config_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `RunnableConfig['configurable']` cleanly overrides base settings."""
    get_settings.cache_clear()
    monkeypatch.setenv("DRA_MAX_PARALLEL_RESEARCHERS", "4")

    cfg: RunnableConfig = {
        "configurable": {
            "max_parallel_researchers": 2,
            "require_plan_approval": True,
            "unknown_key": "ignored",
        }
    }
    effective = Settings.from_runnable_config(cfg)
    assert effective.max_parallel_researchers == 2
    assert effective.require_plan_approval is True
    assert effective.max_cost_usd == 3.0
    get_settings.cache_clear()
