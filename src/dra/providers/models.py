"""Model factory and resilient structured-output helper (T2.2)."""

from __future__ import annotations

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from dra.config import Settings

ModelRole = Literal["strong", "medium", "economy", "fallback"]


def resolve_model_name(role: ModelRole, settings: Settings) -> str:
    """Return configured `<provider>:<model>` identifier for a given role."""
    if role == "strong":
        return settings.model_strong
    if role == "medium":
        return settings.model_medium
    if role == "economy":
        return settings.model_economy
    return settings.model_fallback or settings.model_medium


def get_chat_model(
    role: ModelRole = "strong",
    *,
    settings: Settings | None = None,
    override_model: BaseChatModel | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Instantiate a chat model via `init_chat_model`, or return an injected test model."""
    if override_model is not None:
        return override_model
    cfg = settings or Settings()
    model_name = resolve_model_name(role, cfg)
    temp = cfg.model_temperature if temperature is None else temperature
    return init_chat_model(model_name, temperature=temp)


async def invoke_structured[TModel: BaseModel](
    model: BaseChatModel,
    schema: type[TModel],
    messages: list[BaseMessage] | str,
    *,
    max_retries: int = 3,
    config: RunnableConfig | None = None,
) -> TModel:
    """Invoke a chat model with structured output and retry protection."""
    chain = model.with_structured_output(schema).with_retry(stop_after_attempt=max_retries)
    result = await chain.ainvoke(messages, config=config)
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)
