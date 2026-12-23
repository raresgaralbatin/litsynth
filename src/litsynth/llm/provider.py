"""LLM provider abstraction — swap between Anthropic / OpenAI / Ollama / etc.

The synthesizer, drift LLM step, and any future LLM-using module
should depend on ``BaseLLMProvider``, NOT on a specific provider SDK.
The factory ``get_llm_provider()`` reads the ``LLM_PROVIDER``
environment variable (and a ``.env`` file at the project root, if
present) and constructs the right concrete subclass.

This module is deliberately small and transparent — each provider has
its own ~20-line adapter so a reader can see exactly which SDK call we
make. No third-party abstraction layer (no LiteLLM, no LangChain) — the
project's design principle is "no opaque wrappers around core analysis
logic" (see AGENTS.md).

Available providers (selected via ``LLM_PROVIDER`` env var):

    anthropic   Default. Uses the ``anthropic`` SDK. Reads
                ``ANTHROPIC_API_KEY``.
    openai      Uses the ``openai`` SDK. Reads ``OPENAI_API_KEY``.
                Install with: ``pip install '.[llm-openai]'``.
    ollama      Local-only via the Ollama daemon. No API key. Reads
                ``OLLAMA_HOST`` (default ``http://localhost:11434``).
                Install with: ``pip install '.[llm-ollama]'``.

Override the per-provider default model via ``LLM_MODEL``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

ProviderName = Literal["anthropic", "openai", "ollama"]


class LLMSettings(BaseSettings):
    """Provider selection + credentials, loaded from environment + .env.

    Pydantic-settings searches for variables in this order:
      1. Process environment (highest priority)
      2. ``.env`` file at the project root
      3. Defaults defined below

    Field names are case-insensitive at load time, so both
    ``ANTHROPIC_API_KEY`` and ``anthropic_api_key`` work in .env.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_provider: ProviderName = "anthropic"
    llm_model: str | None = None
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_host: str = "http://localhost:11434"


@dataclass
class CompletionResult:
    """Provider-neutral wrapper for a single LLM completion."""

    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    provider: ProviderName


class BaseLLMProvider(ABC):
    """Unified interface for all LLM providers.

    All providers expose a single ``complete()`` method. We deliberately
    do NOT abstract streaming, tool use, or vision — those features are
    too provider-specific to wrap cleanly. Modules that need them
    should depend on the underlying SDK directly.
    """

    name: ProviderName
    model: str

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> CompletionResult:
        """Return the model's response to a (system, user) prompt pair."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider can actually be called.

        Used by the synthesizer to fall back to mock mode cleanly when a
        credential is missing or a local daemon is not running."""


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude via the official ``anthropic`` SDK."""

    name: ProviderName = "anthropic"
    DEFAULT_MODEL = "claude-sonnet-4-5"

    def __init__(self, api_key: str | None, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model or self.DEFAULT_MODEL

    def is_available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system, user, max_tokens=1024, temperature=0.0) -> CompletionResult:
        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key)
        resp = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if hasattr(b, "text"))
        usage = resp.usage
        return CompletionResult(
            text=text,
            model=self.model,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            provider=self.name,
        )


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT via the official ``openai`` SDK.

    Also works with any OpenAI-compatible endpoint (vLLM, Together,
    Groq, Fireworks, OpenRouter, local llama-cpp-python servers) by
    setting ``OPENAI_BASE_URL`` in the environment. The SDK picks that
    up automatically — no code change here required.
    """

    name: ProviderName = "openai"
    DEFAULT_MODEL = "gpt-4o"

    def __init__(self, api_key: str | None, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model or self.DEFAULT_MODEL

    def is_available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system, user, max_tokens=1024, temperature=0.0) -> CompletionResult:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        usage = resp.usage
        return CompletionResult(
            text=resp.choices[0].message.content or "",
            model=self.model,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            provider=self.name,
        )


class OllamaProvider(BaseLLMProvider):
    """Ollama (local LLM daemon) — no API key, no cost, no network.

    Requires the Ollama daemon to be running and the target model to be
    pulled (``ollama pull llama3.2``). ``is_available()`` does NOT ping
    the daemon — that would slow every is_available() check. We assume
    if you've selected Ollama, the daemon is your problem.
    """

    name: ProviderName = "ollama"
    DEFAULT_MODEL = "llama3.2"

    def __init__(self, host: str = "http://localhost:11434", model: str | None = None) -> None:
        self.host = host
        self.model = model or self.DEFAULT_MODEL

    def is_available(self) -> bool:
        # Cheap check: just verify the package is importable. Daemon
        # reachability is checked on first .complete() call.
        try:
            import ollama  # noqa: F401
            return True
        except ImportError:
            return False

    def complete(self, system, user, max_tokens=1024, temperature=0.0) -> CompletionResult:
        import ollama

        client = ollama.Client(host=self.host)
        resp = client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={"num_predict": max_tokens, "temperature": temperature},
        )
        return CompletionResult(
            text=resp["message"]["content"],
            model=self.model,
            input_tokens=resp.get("prompt_eval_count"),
            output_tokens=resp.get("eval_count"),
            provider=self.name,
        )


def get_llm_provider(settings: LLMSettings | None = None) -> BaseLLMProvider:
    """Construct the LLM provider selected by env var ``LLM_PROVIDER``.

    Pass an explicit ``settings`` to override env-driven selection (the
    main use case is testing). Otherwise the default ``LLMSettings()``
    loads from process env + ``.env`` file.
    """
    settings = settings or LLMSettings()
    name = settings.llm_provider
    model = settings.llm_model

    if name == "anthropic":
        return AnthropicProvider(api_key=settings.anthropic_api_key, model=model)
    if name == "openai":
        return OpenAIProvider(api_key=settings.openai_api_key, model=model)
    if name == "ollama":
        return OllamaProvider(host=settings.ollama_host, model=model)
    raise ValueError(
        f"Unknown LLM_PROVIDER: {name!r}. Supported: anthropic, openai, ollama."
    )


__all__ = [
    "BaseLLMProvider",
    "AnthropicProvider",
    "OpenAIProvider",
    "OllamaProvider",
    "CompletionResult",
    "LLMSettings",
    "ProviderName",
    "get_llm_provider",
]
