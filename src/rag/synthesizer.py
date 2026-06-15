"""LLM cited-answer synthesis over retrieved abstracts.

Takes the top-K retrieved papers and produces a paragraph-length cited answer.
Real path uses the Anthropic SDK (same pattern as src/llm/extractor.py and
src/text_mining/drift.py). Mock path returns a deterministic templated answer
listing the retrieved papers without making API calls — useful for testing the
rest of the pipeline without spend.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from src.rag.retriever import RetrievedPaper
from src.rag.settings import RagSettings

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
    """Wraps the Anthropic SDK; falls back to mock if no key or mock=true."""

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings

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
        use_mock = self.settings.synthesis.mock or not os.environ.get("ANTHROPIC_API_KEY")
        if use_mock:
            logger.info("Synthesizer: mock mode (no ANTHROPIC_API_KEY or mock=true)")
            return self._mock_answer(question, retrieved)
        return self._real_answer(question, retrieved)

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
                f"[MOCK SYNTHESIS] Set ANTHROPIC_API_KEY and synthesis.mock=false "
                f"in config/rag.yaml to enable real Claude responses.",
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
        self, question: str, retrieved: list[RetrievedPaper]
    ) -> SynthesisResult:
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        prompt = self._build_prompt(question, retrieved)
        resp = client.messages.create(
            model=self.settings.synthesis.model,
            max_tokens=self.settings.synthesis.max_tokens,
            system=self.settings.synthesis.system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in resp.content if hasattr(block, "text"))
        usage = resp.usage
        return SynthesisResult(
            answer_text=text,
            used_mock=False,
            model_used=self.settings.synthesis.model,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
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
