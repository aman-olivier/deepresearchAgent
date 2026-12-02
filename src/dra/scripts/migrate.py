"""Database/checkpointer migration script for self-host Postgres deployments (T6.2)."""

from __future__ import annotations

import asyncio
import sys

from dra.config import Settings
from dra.providers.persistence import open_checkpointer


async def run_migrations() -> int:
    """Initialize Postgres checkpointer tables if running in self-host mode."""
    settings = Settings()
    if settings.deployment_mode == "langsmith":
        print("LangSmith Deployment selected: persistence is managed by Agent Server.")
        return 0
    if settings.database_uri is None:
        print("No DATABASE_URI configured; skipping Postgres migration.")
        return 0
    async with open_checkpointer(settings) as cp:
        if cp is None:
            print("No checkpointer returned.")
            return 1
    print("PostgresSaver schema setup completed successfully.")
    return 0


def main() -> None:
    """CLI entrypoint."""
    sys.exit(asyncio.run(run_migrations()))


if __name__ == "__main__":
    main()
