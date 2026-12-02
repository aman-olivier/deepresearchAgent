"""Optional long-term memory for user preferences & trusted sources via BaseStore (T8.4)."""

from __future__ import annotations

from typing import Literal

from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field


class UserPreferences(BaseModel):
    """Persisted preferences per user (enabled only after measured A/B gain)."""

    preferred_language: Literal["fr", "en"] = "fr"
    trusted_domains: list[str] = Field(default_factory=list)
    report_style: Literal["concise", "detailed"] = "detailed"


async def load_user_preferences(store: BaseStore | None, user_id: str) -> UserPreferences:
    """Load persisted user preferences from LangGraph `BaseStore`."""
    if store is None or not user_id:
        return UserPreferences()
    item = await store.aget(("user_preferences", user_id), "profile")
    if item is None or not isinstance(item.value, dict):
        return UserPreferences()
    return UserPreferences.model_validate(item.value)


async def save_user_preferences(
    store: BaseStore | None, user_id: str, prefs: UserPreferences
) -> None:
    """Persist user preferences into LangGraph `BaseStore`."""
    if store is None or not user_id:
        return
    await store.aput(("user_preferences", user_id), "profile", prefs.model_dump())
