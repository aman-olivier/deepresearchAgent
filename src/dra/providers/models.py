"""Model factory and resilient structured-output helper (T2.2)."""

from __future__ import annotations

import asyncio
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, SecretStr

from dra.config import Settings, get_settings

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


def resolve_api_key(model_name: str, settings: Settings) -> str | None:
    """Resolve provider API key from `Settings` based on the `<provider>:<model>` prefix."""
    provider = model_name.split(":", 1)[0].lower() if ":" in model_name else model_name.lower()
    if provider.startswith("deepseek"):
        secret: SecretStr | None = settings.deepseek_api_key
    elif provider.startswith("openai"):
        secret = settings.openai_api_key
    elif provider.startswith("google"):
        secret = settings.google_api_key
    elif provider.startswith("anthropic"):
        secret = settings.anthropic_api_key
    else:
        secret = None
    if secret is None:
        return None
    val = secret.get_secret_value().strip()
    return val or None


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
    cfg = settings or get_settings()
    model_name = resolve_model_name(role, cfg)
    temp = cfg.model_temperature if temperature is None else temperature
    api_key = resolve_api_key(model_name, cfg)
    if api_key:
        return init_chat_model(model_name, temperature=temp, api_key=api_key)
    return init_chat_model(model_name, temperature=temp)


async def aget_chat_model(
    role: ModelRole = "strong",
    *,
    settings: Settings | None = None,
    override_model: BaseChatModel | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Instantiate a chat model off the event loop so lazy imports never trigger BlockBuster."""
    if override_model is not None:
        return override_model
    return await asyncio.to_thread(
        get_chat_model,
        role,
        settings=settings,
        override_model=None,
        temperature=temperature,
    )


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
