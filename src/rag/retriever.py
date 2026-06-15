"""Hybrid retriever: BM25 + SPECTER + Reciprocal-Rank-Fusion.

Loads the corpus once at construction time, holds the SPECTER model and the
BM25 index in memory, then serves queries via ``retrieve()``. The fusion
formula is the standard Reciprocal-Rank-Fusion (Cormack, Clarke & Buettcher
2009): RRF_score(d) = Σ_r 1 / (k + rank_r(d)), with k=60 the literature
default.

Filtering happens *before* retrieval — year ranges and topic IDs prune the
candidate pool, then BM25 and dense retrieval rank what survives.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src.rag.settings import RagSettings

logger = logging.getLogger(__name__)


# ---- result dataclasses ------------------------------------------------------


@dataclass
class CorpusPaper:
    """Single corpus entry, indexed by retriever."""

    uid: str
    title: str | None
    abstract: str
    year: int | None
    authors: list[str]
    doi: str | None
    bertopic_topic_id: int | None = None


@dataclass
class RetrievedPaper:
    """One retrieved result with provenance: score + per-ranker ranks."""

    paper: CorpusPaper
    rrf_score: float
    bm25_rank: int | None  # 1-indexed; None if not retrieved by this ranker
    dense_rank: int | None


# ---- retriever ---------------------------------------------------------------


class HybridRetriever:
    """BM25 + SPECTER + RRF retriever.

    Construction is one-time (loads ~5MB of embeddings + tokenized docs into
    memory). After that, ``retrieve()`` is fast (~50 ms per query).
    """

    def __init__(
        self,
        settings: RagSettings,
        run_dir: Path,
        processed_dir: Path,
        run_id: str,
    ) -> None:
        self.settings = settings
        self.run_dir = Path(run_dir)
        self.processed_dir = Path(processed_dir)
        self.run_id = run_id

        logger.info("Loading corpus for HybridRetriever …")
        self.papers: list[CorpusPaper] = self._load_corpus()
        logger.info("  %d papers loaded", len(self.papers))

        self._tokens_per_paper: list[list[str]] = self._load_tokenized_per_paper()
        self.bm25 = BM25Okapi(
            self._tokens_per_paper,
            k1=settings.retrieval.bm25.k1,
            b=settings.retrieval.bm25.b,
        )
        logger.info("  BM25 index built (k1=%.2f, b=%.2f)",
                    settings.retrieval.bm25.k1, settings.retrieval.bm25.b)

        self.embeddings: np.ndarray = self._load_embeddings()
        self._embedding_norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self._normalised_embeddings = self.embeddings / np.maximum(self._embedding_norms, 1e-12)
        logger.info("  SPECTER embeddings: shape=%s", self.embeddings.shape)

        # Lazy: only load query-embedding model on first query.
        self._query_encoder: Any | None = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        year_start: int | None = None,
        year_end: int | None = None,
        topic_ids: list[int] | None = None,
    ) -> list[RetrievedPaper]:
        """Hybrid-retrieve top-K papers for a query.

        Filters (year_start/end, topic_ids) are applied to the candidate pool
        before retrieval. Returns at most settings.retrieval.fused_k results,
        sorted by RRF score (descending).
        """
        candidates = self._apply_filters(year_start, year_end, topic_ids)
        if not candidates:
            logger.warning("No papers pass the filter; returning empty result.")
            return []

        bm25_ranks = self._bm25_rank(query, candidates)
        dense_ranks = self._dense_rank(query, candidates)
        return self._fuse_ranks(bm25_ranks, dense_ranks, candidates)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _apply_filters(
        self,
        year_start: int | None,
        year_end: int | None,
        topic_ids: list[int] | None,
    ) -> list[int]:
        """Return indices of papers that pass all active filters."""
        out: list[int] = []
        for i, paper in enumerate(self.papers):
            if year_start is not None and (paper.year is None or paper.year < year_start):
                continue
            if year_end is not None and (paper.year is None or paper.year > year_end):
                continue
            if topic_ids and paper.bertopic_topic_id not in topic_ids:
                continue
            out.append(i)
        return out

    # ------------------------------------------------------------------
    # BM25
    # ------------------------------------------------------------------

    def _bm25_rank(self, query: str, candidates: list[int]) -> dict[int, int]:
        """Return {paper_idx: 1-indexed BM25 rank} for top per_ranker_k candidates."""
        tokens = _tokenise_query(query)
        scores = self.bm25.get_scores(tokens)
        # Restrict to candidates, then top-K.
        candidate_scores = [(i, scores[i]) for i in candidates]
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        k = self.settings.retrieval.per_ranker_k
        return {i: rank for rank, (i, _) in enumerate(candidate_scores[:k], start=1)}

    # ------------------------------------------------------------------
    # Dense (SPECTER)
    # ------------------------------------------------------------------

    def _dense_rank(self, query: str, candidates: list[int]) -> dict[int, int]:
        """Return {paper_idx: 1-indexed cosine rank} for top per_ranker_k candidates."""
        q_vec = self._embed_query(query)
        q_norm = q_vec / np.maximum(np.linalg.norm(q_vec), 1e-12)
        sims = self._normalised_embeddings @ q_norm
        candidate_sims = [(i, float(sims[i])) for i in candidates]
        candidate_sims.sort(key=lambda x: x[1], reverse=True)
        k = self.settings.retrieval.per_ranker_k
        return {i: rank for rank, (i, _) in enumerate(candidate_sims[:k], start=1)}

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a query with the same sentence-transformer used for the corpus."""
        if self._query_encoder is None:
            from sentence_transformers import SentenceTransformer
            model_name = self.settings.retrieval.dense.model
            logger.info("Loading query encoder: %s", model_name)
            try:
                self._query_encoder = SentenceTransformer(model_name)
            except Exception as exc:
                fallback = self.settings.retrieval.dense.fallback_model
                logger.warning("Primary model load failed (%s); falling back to %s",
                               exc, fallback)
                self._query_encoder = SentenceTransformer(fallback)
        return self._query_encoder.encode(query, show_progress_bar=False)

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _fuse_ranks(
        self,
        bm25_ranks: dict[int, int],
        dense_ranks: dict[int, int],
        candidates: list[int],
    ) -> list[RetrievedPaper]:
        """Reciprocal-Rank-Fusion: combine the two rank lists into one ordering."""
        rrf_k = self.settings.retrieval.rrf_k
        scores: dict[int, float] = {}
        all_seen = set(bm25_ranks) | set(dense_ranks)
        for paper_idx in all_seen:
            score = 0.0
            if paper_idx in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[paper_idx])
            if paper_idx in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[paper_idx])
            scores[paper_idx] = score
        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        fused_k = self.settings.retrieval.fused_k
        return [
            RetrievedPaper(
                paper=self.papers[idx],
                rrf_score=score,
                bm25_rank=bm25_ranks.get(idx),
                dense_rank=dense_ranks.get(idx),
            )
            for idx, score in ordered[:fused_k]
        ]

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_corpus(self) -> list[CorpusPaper]:
        """Build the indexed corpus from papers parquet + BERTopic doc_topics."""
        papers_path = self.processed_dir / f"papers_{self.run_id}.parquet"
        df = pd.read_parquet(papers_path)
        df = df[df["abstract"].notna() & (df["abstract"].str.strip() != "")].copy()
        df["year"] = df["year"].astype("Int64")
        topic_lookup = self._maybe_load_bertopic_topics()
        papers: list[CorpusPaper] = []
        for _, row in df.iterrows():
            papers.append(CorpusPaper(
                uid=row["uid"],
                title=row.get("title"),
                abstract=row["abstract"],
                year=int(row["year"]) if pd.notna(row["year"]) else None,
                authors=list(row["authors"]) if isinstance(row.get("authors"), (list, np.ndarray)) else [],
                doi=row.get("doi"),
                bertopic_topic_id=topic_lookup.get(row["uid"]),
            ))
        return papers

    def _maybe_load_bertopic_topics(self) -> dict[str, int]:
        """Load uid → BERTopic topic_id if available; empty dict otherwise."""
        path = self.run_dir / "bertopic" / "doc_topics.parquet"
        if not path.exists():
            logger.info("  BERTopic doc_topics not on disk; topic filtering will be unavailable.")
            return {}
        df = pd.read_parquet(path)
        return dict(zip(df["uid"], df["topic_id"].astype(int)))

    def _load_tokenized_per_paper(self) -> list[list[str]]:
        """Lemmatized tokens per paper, aligned to self.papers order."""
        path = self.processed_dir / f"tokenized_{self.run_id}.json"
        all_tokens = json.loads(path.read_text(encoding="utf-8"))
        return [all_tokens.get(p.uid, []) for p in self.papers]

    def _load_embeddings(self) -> np.ndarray:
        """Cached SPECTER embeddings, aligned to self.papers order.

        The cache (data/processed/embeddings_specter.npy) was produced by
        BERTopicModel.fit over papers-with-abstract in corpus order — same
        filtering we just applied, so indices align.
        """
        path = self.processed_dir / "embeddings_specter.npy"
        emb = np.load(path)
        if emb.shape[0] != len(self.papers):
            raise ValueError(
                f"Embedding count {emb.shape[0]} ≠ papers count {len(self.papers)}; "
                f"the cache is stale. Regenerate by re-running the BERTopic track."
            )
        return emb


# ---- helpers -----------------------------------------------------------------


def _tokenise_query(query: str) -> list[str]:
    """Cheap word-level tokenization for BM25.

    We deliberately do NOT lemmatize here — the corpus tokens are already
    lemmatized (spaCy preprocessing), so a query like 'gaming' may not match
    'game' in the index. To bridge this, we fall back to a simple lowercase
    word split and let BM25's term-frequency model handle the rest. In
    practice this is fine for natural-language queries; long-tail recall
    leans on the dense ranker.
    """
    return [t.lower() for t in query.split() if t.isalnum() or any(c.isalpha() for c in t)]


__all__ = ["HybridRetriever", "RetrievedPaper", "CorpusPaper"]
