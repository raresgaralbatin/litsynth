"""Retrieval-augmented Q&A over the curated corpus.

Three layers:
  - retriever.py   — hybrid BM25 + SPECTER + Reciprocal-Rank-Fusion
  - synthesizer.py — LLM cited-answer generation (Anthropic; mock fallback)
  - api.py         — high-level `answer(question, ...)` entry point

Three interfaces:
  - CLI:       python -m litsynth.rag.ask "question"
  - Streamlit: `litsynth dashboard`
  - Library:   from litsynth.rag import answer
"""

# IMPORTANT: ``_fork_safety`` MUST be imported FIRST. It lives at
# ``src/litsynth/_fork_safety.py`` (top of src/) so the Streamlit dashboard entry
# point can install the same patch BEFORE ``import streamlit`` without
# having to drag in the full ``litsynth.rag`` import chain. See its docstring
# for the macOS fork()/posix_spawn rationale.
from litsynth import _fork_safety  # noqa: F401  -- side-effect import
from litsynth.rag.api import RagAnswer, RetrievedPaper, answer

__all__ = ["RagAnswer", "RetrievedPaper", "answer"]
