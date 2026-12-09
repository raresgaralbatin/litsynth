"""LLM cited-answer synthesis over retrieved abstracts.

Takes the top-K retrieved papers and produces a paragraph-length cited answer.
The real path goes through the provider-neutral ``BaseLLMProvider`` (see
``src/litsynth/llm/provider.py``) so the synthesizer works with Anthropic, OpenAI,
Ollama, or any OpenAI-compatible endpoint. Select the provider via the
``LLM_PROVIDER`` environment variable (default: ``anthropic``).

Mock path returns a deterministic templated answer listing the retrieved
papers without making API calls — useful for testing the rest of the
pipeline without spend, and as a graceful fallback when no provider
credential is available.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from litsynth.llm.provider import BaseLLMProvider, get_llm_provider
from litsynth.rag.retriever import RetrievedPaper
from litsynth.rag.settings import RagSettings

logger = logging.getLogger(__name__)


@dataclass
class SynthesisResult:
    """The LLM's cited answer plus provenance."""

    answer_text: str
    used_mock: bool
    model_used: str | None
    input_tokens: int | None
    output_tokens: int | None


class Synthesizer:
    """Generates a cited answer via a provider-neutral LLM abstraction.

    Falls back to a mock answer when the selected provider is unavailable
    (missing API key, no daemon, etc.) or when ``synthesis.mock=true`` in
    config. Provider selection itself comes from the ``LLM_PROVIDER`` env
    var (anthropic / openai / ollama).
    """

    def __init__(
        self,
        settings: RagSettings,
        provider: BaseLLMProvider | None = None,
    ) -> None:
        self.settings = settings
        # Provider is resolved lazily — passing one explicitly is useful
        # for tests; otherwise we read env at synthesize() time so the
        # value can change between calls in long-running processes.
        self._provider = provider

    def _resolve_provider(self) -> BaseLLMProvider:
        if self._provider is not None:
            return self._provider
        self._provider = get_llm_provider()
        return self._provider

    def synthesize(
        self, question: str, retrieved: list[RetrievedPaper]
    ) -> SynthesisResult:
        """Generate a cited answer from the retrieved papers."""
        if not self.settings.synthesis.enabled:
            return SynthesisResult(
                answer_text="(synthesis disabled in config; see retrieved papers list above)",
                used_mock=False,
                model_used=None,
                input_tokens=None,
                output_tokens=None,
            )
        # `RAG_USE_LLM=1` overrides synthesis.mock=true from config — used by
        # the CLI's `--llm` flag and by the widget/dashboard's opt-in toggle.
        # Allows config to default to mock (zero-cost out of the box) while
        # giving a single env-var lever to enable real LLM synthesis.
        env_override = os.environ.get("RAG_USE_LLM", "").strip().lower() in ("1", "true", "yes")
        if self.settings.synthesis.mock and not env_override:
            logger.info("Synthesizer: mock mode (synthesis.mock=true in config)")
            return self._mock_answer(question, retrieved)
        provider = self._resolve_provider()
        if not provider.is_available():
            logger.info(
                "Synthesizer: mock mode (provider %s unavailable — missing "
                "credential or daemon)", provider.name,
            )
            return self._mock_answer(question, retrieved)
        return self._real_answer(question, retrieved, provider)

    # ------------------------------------------------------------------
    # Mock path
    # ------------------------------------------------------------------

    def _mock_answer(
        self, question: str, retrieved: list[RetrievedPaper]
    ) -> SynthesisResult:
        if not retrieved:
            text = (
                f"[MOCK] No papers retrieved for question: {question!r}. "
                "Either the corpus contains no matching content or the filters "
                "are too restrictive."
            )
        else:
            lines = [
                "[MOCK SYNTHESIS] Set ANTHROPIC_API_KEY and synthesis.mock=false "
                "in config/rag.yaml to enable real Claude responses.",
                "",
                f"Question: {question}",
                "",
                f"Retrieved {len(retrieved)} relevant papers (top by RRF score):",
            ]
            for i, rp in enumerate(retrieved, start=1):
                yr = rp.paper.year or "n/a"
                title = rp.paper.title or "(no title)"
                lines.append(f"[{i}] {title} ({yr}) — RRF={rp.rrf_score:.4f}")
            text = "\n".join(lines)
        return SynthesisResult(
            answer_text=text,
            used_mock=True,
            model_used=None,
            input_tokens=None,
            output_tokens=None,
        )

    # ------------------------------------------------------------------
    # Real LLM path
    # ------------------------------------------------------------------

    def _real_answer(
        self,
        question: str,
        retrieved: list[RetrievedPaper],
        provider: BaseLLMProvider,
    ) -> SynthesisResult:
        # Note: config-side `synthesis.model` is treated as a hint, not a
        # mandate. The provider's own .model (from LLM_MODEL env or its
        # default) wins because different providers need different model
        # names ("claude-sonnet-4-5" vs "gpt-4o" vs "llama3.2"); a single
        # YAML field cannot be valid across all of them.
        prompt = self._build_prompt(question, retrieved)
        result = provider.complete(
            system=self.settings.synthesis.system_prompt,
            user=prompt,
            max_tokens=self.settings.synthesis.max_tokens,
            temperature=0.0,
        )
        return SynthesisResult(
            answer_text=result.text,
            used_mock=False,
            model_used=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )

    @staticmethod
    def _build_prompt(question: str, retrieved: list[RetrievedPaper]) -> str:
        """Assemble the prompt with retrieved abstracts as numbered context."""
        paper_blocks = []
        for i, rp in enumerate(retrieved, start=1):
            yr = rp.paper.year if rp.paper.year is not None else "n/a"
            authors = "; ".join(rp.paper.authors[:3]) if rp.paper.authors else "(unknown authors)"
            if len(rp.paper.authors) > 3:
                authors += ", et al."
            title = rp.paper.title or "(untitled)"
            paper_blocks.append(
                f"[{i}] {title} ({yr}) — {authors}\nDOI: {rp.paper.doi or 'n/a'}\n"
                f"Abstract: {rp.paper.abstract}"
            )
        joined = "\n\n---\n\n".join(paper_blocks)
        return (
            f"Question:\n{question}\n\n"
            f"Retrieved papers (numbered for citation):\n\n{joined}\n\n"
            f"Write a concise cited answer to the question using only these papers. "
            f"Cite paper numbers in square brackets like [3]. If the papers do not "
            f"answer the question, say so explicitly."
        )


__all__ = ["Synthesizer", "SynthesisResult"]
