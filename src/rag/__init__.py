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

from src.rag.api import RagAnswer, RetrievedPaper, answer

__all__ = ["RagAnswer", "RetrievedPaper", "answer"]
