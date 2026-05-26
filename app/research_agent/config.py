"""Runtime configuration for the research agent.

Configuration is intentionally environment-first because production LLM
systems usually run in container platforms where settings are injected by
Kubernetes, Azure Container Apps, App Service, GitHub Actions, or a secret
manager. A small typed settings object keeps the rest of the codebase free from
direct `os.environ` lookups and gives tests an easy way to override behavior.

The project has safe local defaults:

- `LLM_PROVIDER=mock` returns deterministic structured outputs without a model
  API key.
- `SEARCH_PROVIDER=sample` returns deterministic source snippets without a web
  search API key.

Switch those to `litellm` and `tavily` for realistic production runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Literal

from dotenv import load_dotenv

LLMProvider = Literal["mock", "litellm"]
SearchProvider = Literal["sample", "tavily"]
SearchDepth = Literal["basic", "advanced"]


def _bool_from_env(name: str, default: bool) -> bool:
    """Read a permissive boolean from the environment.

    Environment variables arrive as strings, and different platforms encode
    booleans differently. This helper accepts the common true values used in
    `.env`, Docker Compose, CI systems, and cloud configuration panels.
    """

    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _int_from_env(name: str, default: int) -> int:
    """Read an integer from the environment with a clear fallback.

    The fallback avoids crashing the UI during local experimentation when a
    value is missing or temporarily malformed. Production deployments should
    still validate their environment at release time.
    """

    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _float_from_env(name: str, default: float) -> float:
    """Read a float from the environment with a clear fallback."""

    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings shared by the UI, CLI, graph, and adapters.

    The class is frozen so it can safely be used as a Streamlit cache key and
    passed between layers without accidental mutation. When a caller needs a
    variant, use `settings.with_overrides(...)` rather than modifying fields.
    """

    app_env: str = "local"
    log_level: str = "INFO"

    llm_provider: LLMProvider = "mock"
    llm_model: str = "openai/gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1800

    search_provider: SearchProvider = "sample"
    tavily_api_key: str | None = None
    tavily_search_depth: SearchDepth = "basic"
    tavily_include_raw_content: bool = False
    tavily_timeout_seconds: int = 30

    default_max_sections: int = 4
    default_max_sources_per_section: int = 5
    default_recency_days: int = 0

    def with_overrides(self, **overrides: Any) -> Settings:
        """Return a copy of the settings with selected fields changed.

        This method is useful for UI controls: the sidebar can override model,
        search provider, section count, or temperature without re-reading the
        whole environment or mutating global state.
        """

        return replace(self, **overrides)

    @property
    def uses_live_llm(self) -> bool:
        """Return whether the configured model provider makes external calls."""

        return self.llm_provider == "litellm"

    @property
    def uses_live_search(self) -> bool:
        """Return whether the configured search provider makes external calls."""

        return self.search_provider == "tavily"


def load_settings(load_env_file: bool = True) -> Settings:
    """Load settings from `.env` and process environment variables.

    Args:
        load_env_file: When true, load values from a local `.env` file before
            reading `os.environ`. Tests can set this to false for isolation.

    Returns:
        A frozen `Settings` object with safe defaults and environment overrides.
    """

    if load_env_file:
        load_dotenv()

    llm_provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    if llm_provider not in {"mock", "litellm"}:
        llm_provider = "mock"

    search_provider = os.getenv("SEARCH_PROVIDER", "sample").strip().lower()
    if search_provider not in {"sample", "tavily"}:
        search_provider = "sample"

    search_depth = os.getenv("TAVILY_SEARCH_DEPTH", "basic").strip().lower()
    if search_depth not in {"basic", "advanced"}:
        search_depth = "basic"

    return Settings(
        app_env=os.getenv("APP_ENV", "local"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        llm_provider=llm_provider,  # type: ignore[arg-type]
        llm_model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        llm_temperature=_float_from_env("LLM_TEMPERATURE", 0.2),
        llm_max_tokens=_int_from_env("LLM_MAX_TOKENS", 1800),
        search_provider=search_provider,  # type: ignore[arg-type]
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        tavily_search_depth=search_depth,  # type: ignore[arg-type]
        tavily_include_raw_content=_bool_from_env("TAVILY_INCLUDE_RAW_CONTENT", False),
        tavily_timeout_seconds=_int_from_env("TAVILY_TIMEOUT_SECONDS", 30),
        default_max_sections=_int_from_env("DEFAULT_MAX_SECTIONS", 4),
        default_max_sources_per_section=_int_from_env("DEFAULT_MAX_SOURCES_PER_SECTION", 5),
        default_recency_days=_int_from_env("DEFAULT_RECENCY_DAYS", 0),
    )
