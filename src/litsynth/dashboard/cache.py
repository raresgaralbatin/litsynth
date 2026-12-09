"""Streamlit caching layer.

Wraps the pure loaders from src/litsynth/dashboard/utils/loaders.py with `@st.cache_data`
so navigation between pages is fast (~50 ms) after the first load. The cache
key is the run_id; switching runs invalidates automatically.

Heavy resources (the RAG retriever, sentence-transformer model) use
`@st.cache_resource` instead — they survive across runs in the same session
but aren't recomputed on every navigation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from litsynth.dashboard.utils import discovery, loaders
from litsynth.rag.retriever import HybridRetriever
from litsynth.rag.settings import RagSettings

# =============================================================================
# Registry (runs available on disk)
# =============================================================================


@st.cache_data(show_spinner=False)
def cached_registry(outputs_root: str) -> discovery.CorpusRegistry:
    """Cached run discovery. Key on the outputs_root path."""
    return discovery.discover_runs(Path(outputs_root))


# =============================================================================
# Per-run table loaders
# =============================================================================


@st.cache_data(show_spinner="Loading paper index…")
def cached_all_methods_table(run_dir: str) -> pd.DataFrame:
    return loaders.load_all_methods_table(Path(run_dir))


@st.cache_data(show_spinner="Loading BERTopic topic info…")
def cached_bertopic_topic_info(run_dir: str, variant: str = "bertopic") -> pd.DataFrame:
    return loaders.load_bertopic_topic_info(Path(run_dir), variant)


@st.cache_data(show_spinner="Loading BERTopic keywords…")
def cached_bertopic_topic_keywords(run_dir: str, variant: str = "bertopic") -> dict:
    return loaders.load_bertopic_topic_keywords(Path(run_dir), variant)


@st.cache_data(show_spinner="Loading BERTopic doc-topics…")
def cached_bertopic_doc_topics(run_dir: str, variant: str = "bertopic") -> pd.DataFrame:
    return loaders.load_bertopic_doc_topics(Path(run_dir), variant)


@st.cache_data(show_spinner="Loading classical track…")
def cached_classical_topic_words(
    run_dir: str, method: str, variant: str = "classical"
) -> dict:
    return loaders.load_classical_topic_words(Path(run_dir), method, variant)


@st.cache_data(show_spinner=False)
def cached_classical_doc_topics(
    run_dir: str, method: str, variant: str = "classical"
) -> pd.DataFrame:
    return loaders.load_classical_doc_topics(Path(run_dir), method, variant)


@st.cache_data(show_spinner="Loading cooccurrence summary…")
def cached_cooccurrence_summary(
    run_dir: str, variant: str = "cooccurrence"
) -> list[dict]:
    return loaders.load_cooccurrence_summary(Path(run_dir), variant)


@st.cache_data(show_spinner=False)
def cached_cooccurrence_papers(
    run_dir: str, variant: str = "cooccurrence"
) -> pd.DataFrame:
    return loaders.load_cooccurrence_papers(Path(run_dir), variant)


# Consensus + Drift caches were removed on 2026-06-20 along with the tracks
# themselves (Idea 1 and Idea 3 from INNOVATION_IDEAS.md). The supervisor-
# facing tool no longer surfaces those analyses; git history preserves the
# previous implementations if a future contributor wants to revive them.


# =============================================================================
# RAG retriever (heavy, lives in cache_resource)
# =============================================================================


@st.cache_resource(show_spinner="Loading RAG retriever (BM25 + SPECTER)…")
def cached_rag_retriever(
    run_dir: str, processed_dir: str, run_id: str, config_path: str
) -> HybridRetriever:
    """One-time RAG retriever construction per (run_dir, processed_dir, run_id)."""
    settings = RagSettings.from_yaml(Path(config_path))
    return HybridRetriever(
        settings=settings,
        run_dir=Path(run_dir),
        processed_dir=Path(processed_dir),
        run_id=run_id,
    )


__all__ = [
    "cached_registry",
    "cached_all_methods_table",
    "cached_bertopic_topic_info",
    "cached_bertopic_topic_keywords",
    "cached_bertopic_doc_topics",
    "cached_classical_topic_words",
    "cached_classical_doc_topics",
    "cached_cooccurrence_summary",
    "cached_cooccurrence_papers",
    "cached_rag_retriever",
]
