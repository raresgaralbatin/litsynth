"""Pydantic settings for the RAG subsystem.

Mirrors the convention used by consensus.py / drift.py: nested config classes
with ``extra="forbid"`` so YAML typos surface immediately. Loaded from
``config/rag.yaml`` via ``RagSettings.from_yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


# ---- retrieval ---------------------------------------------------------------


class BM25Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k1: float = 1.5
    b: float = 0.75


class DenseRetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = "allenai-specter"
    fallback_model: str = "all-MiniLM-L6-v2"


class RerankSettings(BaseModel):
    """Cross-encoder reranking (Tier-1 RAG, added 2026-06-20).

    Cross-encoders score (query, document) pairs jointly — slower than
    bi-encoders (BM25/SPECTER) but typically +10-15 pp recall@5 on
    academic corpora (Reimers & Gurevych 2019). Default model is the
    de-facto small/fast ms-marco-MiniLM-L-6-v2 (~80 MB, ~50 ms / pair on
    CPU). Switch to ``BAAI/bge-reranker-base`` for higher accuracy at
    ~3× the cost.
    """
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 30  # rerank only the top-N from RRF; the tail keeps its RRF order


class SnippetSettings(BaseModel):
    """Per-paper snippet highlighting (Tier-1 RAG, added 2026-06-20).

    For each retrieved paper, find the single sentence in the abstract that
    is most relevant to the query. Uses the cross-encoder if already loaded
    (free, +0 ms model load); falls back to a query-token-overlap heuristic
    otherwise. The chosen sentence is surfaced as ``RetrievedPaper.top_snippet``
    and rendered by the CLI, Jupyter widget, and Streamlit Q&A page.
    """
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    per_ranker_k: int = 30
    fused_k: int = 10
    rrf_k: int = 60
    bm25: BM25Settings = Field(default_factory=BM25Settings)
    dense: DenseRetrievalSettings = Field(default_factory=DenseRetrievalSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    snippet: SnippetSettings = Field(default_factory=SnippetSettings)


# ---- synthesis ---------------------------------------------------------------


class SynthesisSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    model: str = "claude-sonnet-4-5"
    max_tokens: int = 1024
    mock: bool = False
    system_prompt: str = "You are a research-synthesis assistant."


# ---- filters -----------------------------------------------------------------


class YearRangeFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    start: int = 1975
    end: int = 2026


class TopicFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    bertopic_topic_ids: list[int] = Field(default_factory=list)


class FilterSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    year_range: YearRangeFilter = Field(default_factory=YearRangeFilter)
    topic_filter: TopicFilter = Field(default_factory=TopicFilter)


# ---- output ------------------------------------------------------------------


class OutputSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    log_subfolder: str | None = "rag_log"
    save_per_query: bool = True


# ---- top-level ---------------------------------------------------------------


class RagSettings(BaseModel):
    """Top-level RAG settings (config/rag.yaml)."""

    model_config = ConfigDict(extra="forbid")

    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    synthesis: SynthesisSettings = Field(default_factory=SynthesisSettings)
    filters: FilterSettings = Field(default_factory=FilterSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "RagSettings":
        with path.open() as f:
            return cls.model_validate(yaml.safe_load(f))


__all__ = [
    "RagSettings",
    "RetrievalSettings",
    "BM25Settings",
    "DenseRetrievalSettings",
    "RerankSettings",
    "SnippetSettings",
    "SynthesisSettings",
    "FilterSettings",
    "YearRangeFilter",
    "TopicFilter",
    "OutputSettings",
]
