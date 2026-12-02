"""Unit tests for persistence configuration and strict msgpack policy (T3.3)."""

from __future__ import annotations

import os

import pytest
from langgraph.checkpoint.memory import MemorySaver

from dra.config import Settings
from dra.providers.persistence import (
    configure_strict_msgpack,
    open_checkpointer,
    should_manage_persistence,
)


def test_configure_strict_msgpack_sets_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify strict msgpack deserialization variable is enforced."""
    monkeypatch.delenv("LANGGRAPH_STRICT_MSGPACK", raising=False)
    configure_strict_msgpack(strict=True)
    assert os.environ.get("LANGGRAPH_STRICT_MSGPACK") == "true"


async def test_open_checkpointer_respects_deployment_mode() -> None:
    """Verify LangSmith deployment leaves checkpointer None; selfhost uses MemorySaver fallback."""
    ls_settings = Settings(deployment_mode="langsmith")
    assert should_manage_persistence(ls_settings) is False
    async with open_checkpointer(ls_settings) as cp:
        assert cp is None

    sh_settings = Settings(deployment_mode="selfhost", database_uri=None)
    assert should_manage_persistence(sh_settings) is True
    async with open_checkpointer(sh_settings) as cp:
        assert isinstance(cp, MemorySaver)
