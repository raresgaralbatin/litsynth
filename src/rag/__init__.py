"""Retrieval-augmented Q&A over the curated corpus.

Three layers:
  - retriever.py   — hybrid BM25 + SPECTER + Reciprocal-Rank-Fusion
  - synthesizer.py — LLM cited-answer generation (Anthropic; mock fallback)
  - api.py         — high-level `answer(question, ...)` entry point

Three interfaces:
  - CLI:       python -m src.rag.ask "question"
  - Streamlit: streamlit run scripts/rag_dashboard.py
  - Library:   from src.rag import answer
"""

# IMPORTANT: ``_fork_safety`` MUST be imported FIRST, before any other
# RAG module can indirectly trigger ``sentence_transformers``,
# ``transformers``, or ``huggingface_hub`` imports. Those libraries
# spawn ``subprocess.Popen`` calls (telemetry, git probe, tokenizer
# compile) during their own import / first-use, and on macOS the
# default ``fork()`` path crashes inside libnetworkextension's
# ``_pthread_atfork_child_handlers``. The ``_fork_safety`` module
# monkey-patches ``subprocess`` to route through ``posix_spawn``
# instead — read its docstring for the full story.
from src.rag import _fork_safety  # noqa: F401  -- side-effect import

from src.rag.api import RagAnswer, RetrievedPaper, answer

__all__ = ["RagAnswer", "RetrievedPaper", "answer"]
