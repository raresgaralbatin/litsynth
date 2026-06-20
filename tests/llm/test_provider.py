"""Tests for src/llm/provider.py — the multi-provider LLM abstraction.

These tests do NOT call any real LLM API. They verify the factory wires
the right concrete class for each LLM_PROVIDER value, the availability
checks behave correctly when credentials are missing, and the
``.env`` loading path works.

Real-call integration tests would belong in a separate suite gated by a
``--llm`` pytest marker; we deliberately keep this file offline so it
can run in CI without secrets.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.llm.provider import (
    AnthropicProvider,
    BaseLLMProvider,
    LLMSettings,
    OllamaProvider,
    OpenAIProvider,
    get_llm_provider,
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Strip every LLM-related env var so tests are deterministic.

    Without this, a developer with ANTHROPIC_API_KEY exported in their
    shell would see different results from a CI run with no key set.
    """
    for var in (
        "LLM_PROVIDER", "LLM_MODEL", "LLM_MAX_TOKENS", "LLM_TEMPERATURE",
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)


def _settings_no_env_file(**overrides) -> LLMSettings:
    """Construct LLMSettings without reading .env — needed because the
    repo may contain a developer's .env that would leak into tests.
    """
    return LLMSettings(_env_file=None, **overrides)


# ---------------------------------------------------------------------------
# Factory: provider selection
# ---------------------------------------------------------------------------

def test_factory_defaults_to_anthropic():
    provider = get_llm_provider(_settings_no_env_file())
    assert isinstance(provider, AnthropicProvider)
    assert provider.model == AnthropicProvider.DEFAULT_MODEL


def test_factory_picks_openai_when_selected():
    provider = get_llm_provider(_settings_no_env_file(llm_provider="openai"))
    assert isinstance(provider, OpenAIProvider)
    assert provider.model == OpenAIProvider.DEFAULT_MODEL


def test_factory_picks_ollama_when_selected():
    provider = get_llm_provider(_settings_no_env_file(llm_provider="ollama"))
    assert isinstance(provider, OllamaProvider)
    assert provider.model == OllamaProvider.DEFAULT_MODEL


def test_factory_respects_llm_model_override():
    provider = get_llm_provider(
        _settings_no_env_file(llm_provider="anthropic", llm_model="claude-opus-4-8")
    )
    assert provider.model == "claude-opus-4-8"


def test_factory_rejects_unknown_provider(monkeypatch):
    # pydantic_settings is strict about the Literal — confirm that an
    # invalid value is rejected at LLMSettings construction time.
    with pytest.raises(Exception):  # pydantic.ValidationError or similar
        _settings_no_env_file(llm_provider="hallucinated-provider")


# ---------------------------------------------------------------------------
# Availability checks: missing credential = not available
# ---------------------------------------------------------------------------

def test_anthropic_unavailable_without_key():
    provider = AnthropicProvider(api_key=None)
    assert provider.is_available() is False


def test_anthropic_available_with_key():
    provider = AnthropicProvider(api_key="sk-ant-test-not-real")
    assert provider.is_available() is True


def test_openai_unavailable_without_key():
    provider = OpenAIProvider(api_key=None)
    assert provider.is_available() is False


def test_openai_available_with_key():
    provider = OpenAIProvider(api_key="sk-test-not-real")
    assert provider.is_available() is True


def test_ollama_availability_follows_package_install():
    # Ollama doesn't use a key; its availability check just verifies the
    # package can be imported. We don't ping the daemon here.
    provider = OllamaProvider(host="http://localhost:11434")
    try:
        import ollama  # noqa: F401
        expected = True
    except ImportError:
        expected = False
    assert provider.is_available() is expected


# ---------------------------------------------------------------------------
# Env loading: process env beats defaults
# ---------------------------------------------------------------------------

def test_anthropic_api_key_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env-test")
    provider = get_llm_provider(_settings_no_env_file())
    assert isinstance(provider, AnthropicProvider)
    assert provider.api_key == "sk-ant-env-test"
    assert provider.is_available() is True


def test_llm_provider_env_var_switches_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env-test")
    provider = get_llm_provider(_settings_no_env_file())
    assert isinstance(provider, OpenAIProvider)
    assert provider.api_key == "sk-openai-env-test"


def test_llm_model_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    provider = get_llm_provider(_settings_no_env_file())
    assert provider.model == "gpt-4o-mini"


# ---------------------------------------------------------------------------
# .env file loading (round-trip through pydantic-settings)
# ---------------------------------------------------------------------------

def test_dotenv_file_is_read(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "LLM_PROVIDER=openai\n"
        "OPENAI_API_KEY=sk-from-dotenv\n"
    )
    # Re-create settings (no explicit env_file override → reads .env in cwd)
    settings = LLMSettings()
    assert settings.llm_provider == "openai"
    assert settings.openai_api_key == "sk-from-dotenv"


def test_process_env_beats_dotenv(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-dotenv\n")
    monkeypatch.setenv("OPENAI_API_KEY", "from-process-env")
    settings = LLMSettings()
    assert settings.openai_api_key == "from-process-env"


# ---------------------------------------------------------------------------
# Synthesizer-level integration: mock fallback when provider unavailable
# ---------------------------------------------------------------------------

def test_synthesizer_falls_back_to_mock_when_provider_unavailable(monkeypatch):
    """If the selected provider has no credential, the synthesizer must
    return a mock SynthesisResult instead of erroring."""
    from src.rag.settings import RagSettings
    from src.rag.synthesizer import Synthesizer

    # Anthropic provider with no key → is_available() = False
    settings = RagSettings()  # config defaults
    # Force a fresh provider (no real key in this isolated env)
    syn = Synthesizer(settings=settings, provider=AnthropicProvider(api_key=None))
    result = syn.synthesize(question="what is flow?", retrieved=[])
    assert result.used_mock is True
    assert result.model_used is None
