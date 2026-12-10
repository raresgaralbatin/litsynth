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

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from litsynth.hf_models import revision_for
from litsynth.rag.settings import RagSettings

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
    """One retrieved result with provenance: score + per-ranker ranks.

    Fields populated by the optional post-RRF passes:
      - ``rerank_score``: cross-encoder relevance score (higher is better);
        None when ``retrieval.rerank.enabled = false``.
      - ``top_snippet``: highest cross-encoder-scoring sentence from the
        abstract; None when snippet highlighting is disabled or the
        cross-encoder isn't loaded.
    """

    paper: CorpusPaper
    rrf_score: float
    bm25_rank: int | None  # 1-indexed; None if not retrieved by this ranker
    dense_rank: int | None
    rerank_score: float | None = None
    top_snippet: str | None = None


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
        # Lazy: cross-encoder reranker (e.g. ms-marco-MiniLM-L-6-v2). Loaded on
        # the first rerank() call so retrieval works offline / on cold installs.
        self._cross_encoder: Any | None = None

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
        fused = self._fuse_ranks(bm25_ranks, dense_ranks, candidates)

        # Optional post-RRF passes (Tier-1 RAG improvements):
        # 1) Cross-encoder reranking — re-score the top-N with a cross-encoder
        #    (BM25/SPECTER score query and doc independently; cross-encoders
        #    score them jointly, which is more accurate for semantic relevance).
        # 2) Snippet highlighting — for each survivor, pick the most query-
        #    relevant sentence from its abstract for display.
        rerank_cfg = getattr(self.settings.retrieval, "rerank", None)
        if rerank_cfg and rerank_cfg.enabled and fused:
            fused = self._rerank(query, fused, top_k=rerank_cfg.top_k)

        snippet_cfg = getattr(self.settings.retrieval, "snippet", None)
        if snippet_cfg and snippet_cfg.enabled and fused:
            self._add_snippets(query, fused)

        return fused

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
            # Pinned hub commits (config/hf_models.yaml); None loads the cached main.
            try:
                self._query_encoder = SentenceTransformer(
                    model_name, revision=revision_for(model_name))
            except Exception as exc:
                fallback = self.settings.retrieval.dense.fallback_model
                logger.warning("Primary model load failed (%s); falling back to %s",
                               exc, fallback)
                self._query_encoder = SentenceTransformer(
                    fallback, revision=revision_for(fallback))
        return self._query_encoder.encode(query, show_progress_bar=False)

    # ------------------------------------------------------------------
    # Cross-encoder reranking (Tier-1 RAG, 2026-06-20)
    # ------------------------------------------------------------------

    def _load_cross_encoder(self) -> Any:
        """Lazy-load the cross-encoder reranker.

        Cross-encoders score (query, document) pairs jointly — they're slower
        than bi-encoders but typically +10-15 pp recall@5 on academic corpora
        (Reimers & Gurevych 2019). The default ms-marco-MiniLM-L-6-v2 is the
        de-facto small/fast cross-encoder; bge-reranker-base would be larger
        but stronger.
        """
        if self._cross_encoder is not None:
            return self._cross_encoder
        from sentence_transformers import CrossEncoder
        model_name = self.settings.retrieval.rerank.model
        logger.info("Loading cross-encoder reranker: %s", model_name)
        self._cross_encoder = CrossEncoder(model_name, revision=revision_for(model_name))
        return self._cross_encoder

    def _rerank(
        self,
        query: str,
        fused: list[RetrievedPaper],
        top_k: int,
    ) -> list[RetrievedPaper]:
        """Re-score top-N fused results via cross-encoder and resort."""
        n = min(top_k, len(fused))
        head, tail = fused[:n], fused[n:]
        cross = self._load_cross_encoder()
        pairs = [(query, (p.paper.title or "") + ". " + p.paper.abstract) for p in head]
        scores = cross.predict(pairs, show_progress_bar=False)
        for p, s in zip(head, scores, strict=True):
            p.rerank_score = float(s)
        head.sort(key=lambda p: p.rerank_score, reverse=True)
        return head + tail

    # ------------------------------------------------------------------
    # Snippet highlighting (Tier-1 RAG, 2026-06-20)
    # ------------------------------------------------------------------

    def _add_snippets(self, query: str, fused: list[RetrievedPaper]) -> None:
        """Annotate each result with its most query-relevant sentence.

        Uses the cross-encoder if it's already loaded (reranking happened)
        so we get a second free pass; otherwise falls back to a cheap word-
        overlap heuristic that doesn't require any extra model.
        """
        # Cheap path: word-overlap when no cross-encoder is available.
        if self._cross_encoder is None:
            q_tokens = set(_tokenise_query(query))
            for p in fused:
                p.top_snippet = _best_sentence_by_overlap(p.paper.abstract, q_tokens)
            return
        # Cross-encoder path: rescore each sentence per paper.
        for p in fused:
            sentences = _split_sentences(p.paper.abstract)
            if not sentences:
                continue
            pairs = [(query, s) for s in sentences]
            scores = self._cross_encoder.predict(pairs, show_progress_bar=False)
            best_idx = int(np.argmax(scores))
            p.top_snippet = sentences[best_idx].strip()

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
        """Document embeddings of this run, aligned to self.papers order.

        BERTopicModel.fit embeds the papers with an abstract in corpus order (the
        same filtering as _load_corpus) and writes the array with a fingerprint
        beside it (``.meta.json``: document count and a hash of the first ten
        uids). Runs since 2026-09-11 keep their own array in
        ``<run>/bertopic/embeddings.npy``; older runs only have the shared cache
        ``data/processed/embeddings_specter.npy``, which the latest BERTopic fit
        on *any* corpus overwrites. So the run's own array is preferred, and an
        array is used only if its fingerprint matches this corpus: a count check
        alone would accept another corpus of the same size.
        """
        n_docs = len(self.papers)
        uid_hash = _uid_fingerprint([p.uid for p in self.papers])
        rejected: list[str] = []
        for path in (self.run_dir / "bertopic" / "embeddings.npy",
                     self.processed_dir / "embeddings_specter.npy"):
            if not path.exists():
                continue
            meta_path = path.with_suffix(".meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            emb = np.load(path)
            if emb.shape[0] == n_docs and meta.get("uid_hash") == uid_hash:
                logger.info("  Embeddings: %s", path)
                return emb
            rejected.append(f"{path} ({emb.shape[0]} docs, uid hash {meta.get('uid_hash', 'missing')})")
        raise ValueError(
            f"No embeddings for run {self.run_id} ({n_docs} docs, uid hash {uid_hash}). "
            + (f"Rejected: {'; '.join(rejected)}. " if rejected else "")
            + "Re-run the BERTopic track of this run to write them."
        )


# ---- helpers -----------------------------------------------------------------


def _uid_fingerprint(uids: list[str]) -> str:
    """Corpus fingerprint of an embedding array, as BERTopicModel writes it (first ten uids)."""
    return hashlib.sha256("|".join(uids[:10]).encode()).hexdigest()[:12]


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


_SENT_SPLIT = __import__("re").compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _split_sentences(text: str) -> list[str]:
    """Cheap sentence splitter — good enough for academic abstracts.

    Splits on ``.``, ``!``, ``?`` followed by whitespace + uppercase. Avoids
    spaCy / nltk dependencies on the hot retrieval path. Falls back to
    treating the entire text as one sentence if no terminator is found.
    """
    if not text:
        return []
    parts = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return parts or [text.strip()]


def _best_sentence_by_overlap(abstract: str, query_tokens: set[str]) -> str | None:
    """Pick the sentence with the largest fraction of query-token overlap.

    Cheap fallback for snippet highlighting when no cross-encoder is loaded.
    Score = |query ∩ sentence_tokens| / |query| (Jaccard-style). Returns the
    first sentence when no overlap is found anywhere, so the UI never shows
    an empty snippet.
    """
    sentences = _split_sentences(abstract)
    if not sentences or not query_tokens:
        return sentences[0] if sentences else None
    best, best_score = sentences[0], -1.0
    for s in sentences:
        toks = {t.lower() for t in s.split() if t.isalnum() or any(c.isalpha() for c in t)}
        score = len(query_tokens & toks) / max(1, len(query_tokens))
        if score > best_score:
            best, best_score = s, score
    return best


__all__ = ["HybridRetriever", "RetrievedPaper", "CorpusPaper"]
