"""Typed configuration for Deep Research Agent with per-run overrides (T1.2)."""

from __future__ import annotations

import asyncio
import os
from functools import lru_cache
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / `.env` with `DRA_` prefix."""

    model_config = SettingsConfigDict(
        env_prefix="DRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Environment & deployment
    env: Literal["dev", "staging", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    deployment_mode: Literal["langsmith", "selfhost"] = "langsmith"
    app_version: str = "0.1.0"

    # Models by role (init_chat_model format: "<provider>:<model>")
    model_strong: str = "deepseek:deepseek-chat"
    model_medium: str = "deepseek:deepseek-chat"
    model_economy: str = "deepseek:deepseek-chat"
    model_fallback: str | None = None
    model_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # Provider API keys (read from standard unprefixed env vars too via validation_alias)
    deepseek_api_key: SecretStr | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    tavily_api_key: SecretStr | None = Field(default=None, validation_alias="TAVILY_API_KEY")
    langsmith_api_key: SecretStr | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(
        default="deep-research-agent", validation_alias="LANGSMITH_PROJECT"
    )
    langsmith_tracing: bool = Field(default=True, validation_alias="LANGSMITH_TRACING")

    # Search & retrieval flags
    search_provider: Literal["tavily", "duckduckgo", "arxiv", "mock"] = "tavily"
    search_fallback: Literal["duckduckgo", "arxiv", "none"] = "duckduckgo"
    search_max_results: int = Field(default=5, ge=1, le=20)
    search_cache_ttl_seconds: float = Field(default=86400.0, gt=0.0)
    search_cache_path: str = ".dra_cache/search_cache.sqlite"
    search_scope: Literal["web", "hybrid", "internal"] = "web"
    knowledge_base_path: str = ".dra_cache/knowledge_base.sqlite"
    knowledge_max_file_bytes: int = Field(default=10_000_000, ge=10_000, le=50_000_000)
    knowledge_zones: list[str] = Field(default_factory=list)
    knowledge_owner_id: str | None = None

    # Run budgets & depth limits
    max_cost_usd: float = Field(default=3.0, gt=0.0)
    cost_alert_ratio: float = Field(default=0.8, gt=0.0, le=1.0)
    max_duration_seconds: int = Field(default=600, ge=10)
    max_parallel_researchers: int = Field(default=3, ge=1, le=10)
    max_supervisor_iterations: int = Field(default=2, ge=1, le=10)
    max_gap_loops: int = Field(default=1, ge=0, le=5)
    max_tool_calls_per_researcher: int = Field(default=6, ge=1, le=30)
    max_web_searches_per_run: int = Field(default=8, ge=1, le=200)
    max_structured_output_retries: int = Field(default=3, ge=1, le=10)

    # Workflow & HITL flags
    allow_clarification: bool = True
    require_plan_approval: bool = False
    enable_verification: bool = True
    enable_pii_redaction: bool = False
    enable_search_cache: bool = True
    enable_long_term_memory: bool = False

    # Network & security guardrails
    fetch_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    fetch_max_chars: int = Field(default=50_000, ge=1000, le=500_000)
    fetch_max_bytes: int = Field(default=2_000_000, ge=10_000, le=20_000_000)
    fetch_max_redirects: int = Field(default=3, ge=0, le=10)
    respect_robots_txt: bool = True
    allowed_domains: list[str] = Field(default_factory=list)
    blocked_domains: list[str] = Field(
        default_factory=lambda: [
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
            "169.254.169.254",
            "metadata.google.internal",
        ]
    )

    # API auth, rate limiting & data retention (Phase 5)
    api_auth_enabled: bool = False
    api_key: SecretStr | None = None
    jwt_secret: SecretStr | None = None
    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    max_question_chars: int = Field(default=2000, ge=50, le=20_000)
    retention_days: int = Field(default=30, ge=1)

    # Optional self-host persistence
    database_uri: SecretStr | None = Field(default=None, validation_alias="DATABASE_URI")

    @classmethod
    def from_runnable_config(cls, config: RunnableConfig | None = None) -> Settings:
        """Build Settings overridden by `config['configurable']` for per-run overrides."""
        base = get_settings()
        if not config:
            return base
        configurable: dict[str, Any] = config.get("configurable", {}) or {}
        valid_fields = set(cls.model_fields.keys())
        overrides = {
            key: value
            for key, value in configurable.items()
            if key in valid_fields and value is not None
        }
        if not overrides:
            return base
        return base.model_copy(update=overrides)

    @classmethod
    async def afrom_runnable_config(cls, config: RunnableConfig | None = None) -> Settings:
        """Non-blocking `from_runnable_config` avoiding `.env` stat calls inside async loops."""
        if get_settings.cache_info().currsize == 0:
            await asyncio.to_thread(get_settings)
        return cls.from_runnable_config(config)

    def export_to_environ(self) -> None:
        """Populate missing standard provider/tracing env vars from loaded settings."""
        secret_pairs = (
            ("DEEPSEEK_API_KEY", self.deepseek_api_key),
            ("OPENAI_API_KEY", self.openai_api_key),
            ("GOOGLE_API_KEY", self.google_api_key),
            ("ANTHROPIC_API_KEY", self.anthropic_api_key),
            ("TAVILY_API_KEY", self.tavily_api_key),
            ("LANGSMITH_API_KEY", self.langsmith_api_key),
        )
        for env_name, secret in secret_pairs:
            if secret is not None:
                val = secret.get_secret_value().strip()
                if val:
                    os.environ.setdefault(env_name, val)
        os.environ.setdefault("LANGSMITH_PROJECT", self.langsmith_project)
        os.environ.setdefault("LANGSMITH_TRACING", "true" if self.langsmith_tracing else "false")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
