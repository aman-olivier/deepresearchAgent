"""Budget & deadline guard middleware for researcher agents (T3.2)."""

from __future__ import annotations

import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime


class BudgetGuardMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Stops a researcher agent gracefully when wall-clock deadline is exceeded."""

    def __init__(self, *, deadline_epoch: float | None = None) -> None:
        super().__init__()
        self.deadline_epoch = deadline_epoch

    def _check_deadline(self) -> dict[str, Any] | None:
        if self.deadline_epoch is not None and time.time() >= self.deadline_epoch:
            return {
                "messages": [
                    AIMessage(content="Time budget exhausted; returning partial research findings.")
                ],
                "jump_to": "end",
            }
        return None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        _ = (state, runtime)
        return self._check_deadline()

    @hook_config(can_jump_to=["end"])
    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        _ = (state, runtime)
        return self._check_deadline()
