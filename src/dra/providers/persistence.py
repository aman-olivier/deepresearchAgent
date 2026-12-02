"""Durable persistence helpers for self-host PostgresSaver & strict msgpack (T3.3)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from dra.config import Settings

DEFAULT_ALLOWED_MSGPACK_MODULES = (
    "dra.state",
    "dra.config",
    "langchain_core.messages",
)


def configure_strict_msgpack(
    *,
    strict: bool = True,
    allowed_modules: tuple[str, ...] = DEFAULT_ALLOWED_MSGPACK_MODULES,
) -> None:
    """Configure `LANGGRAPH_STRICT_MSGPACK` to restrict checkpoint deserialization."""
    if strict:
        os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    if allowed_modules:
        os.environ.setdefault("LANGGRAPH_MSGPACK_ALLOWLIST", ",".join(allowed_modules))


def should_manage_persistence(settings: Settings) -> bool:
    """Return False for LangSmith Deployment (server-injected), True for self-host."""
    return settings.deployment_mode == "selfhost"


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[Any]:
    """Yield an appropriate checkpointer based on `deployment_mode` and `database_uri`.

    - `langsmith`: yields `None` (managed by LangSmith Deployment / Agent Server).
    - `selfhost` with `database_uri`: opens `AsyncPostgresSaver` with `autocommit=True` and
      `row_factory=dict_row`, calling `await saver.setup()` on first use.
    - `selfhost` without `database_uri`: yields an in-memory `MemorySaver` for local dev/tests.
    """
    configure_strict_msgpack()
    if not should_manage_persistence(settings):
        yield None
        return

    if settings.database_uri is None:
        yield MemorySaver()
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg import AsyncConnection
    from psycopg.rows import DictRow, dict_row

    dsn = settings.database_uri.get_secret_value()
    async with await AsyncConnection[DictRow].connect(
        dsn,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        saver = AsyncPostgresSaver(conn)  # type: ignore[arg-type]
        await saver.setup()
        yield saver
