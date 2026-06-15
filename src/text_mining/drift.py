"""Semantic drift analysis for a focal concept across time.

Three complementary approaches, all reading from existing per-method outputs
and cached embeddings (no upstream re-fits):

  A — Decade SPECTER centroids → pairwise cosine trajectory
      For each time bin, compute the mean cached SPECTER embedding of
      flow-relevant papers. Pairwise cosine between bin centroids measures
      "how far has the focal concept drifted in embedding space."

  B — Diachronic Word2Vec (Hamilton, Leskovec & Jurafsky 2016)
      Train Word2Vec independently per time bin on the tokenized abstracts.
      Per-bin top-K neighbors of the seed concept. Pairwise Jaccard
      overlap between neighbor sets quantifies semantic neighborhood
      drift. We do NOT align embedding spaces across bins (the textbook
      Procrustes alignment matters for direct vector comparisons; for
      neighbor-overlap drift it is unnecessary and risks washing out
      genuine semantic shift).

  C — LLM per-bin framing summary (Anthropic API; mock fallback)
      Claude summarizes "how is the focal concept being framed in these
      abstracts?" for each time bin. Qualitative complement to A and B.

Reads:
  data/processed/papers_{run_id}.parquet      (per-paper year + abstract)
  data/processed/tokenized_{run_id}.json       (per-paper tokenized abstracts)
  data/processed/embeddings_specter.npy        (cached SPECTER embeddings)
  data/outputs/{run_id}/bertopic/topic_keywords.json
  data/outputs/{run_id}/bertopic/doc_topics.parquet

Writes:
  data/outputs/{run_id}/drift/                 (see save_outputs())
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


# =============================================================================
# Settings (Pydantic, extra='forbid')
# =============================================================================


class BinsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["decade", "five_year", "custom"] = "decade"
    start_year: int = 1980
    end_year: int = 2030
    custom_edges: list[int] = Field(default_factory=lambda: [1984, 1995, 2005, 2015, 2026])


class FlowRelevanceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["bertopic_topic_membership", "all", "abstract_mention"] = "bertopic_topic_membership"
    keyword_match: list[str] = Field(default_factory=lambda: ["flow", "flow_experience", "flow_state", "autotelic"])
    top_n_words: int = 10


class ApproachASettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    min_papers_per_bin: int = 10


class Word2VecSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vector_size: int = 100
    window: int = 5
    min_count: int = 5
    workers: int = 1
    epochs: int = 20
    sg: int = 1


class ApproachBSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    min_docs_per_bin: int = 50
    word2vec: Word2VecSettings = Field(default_factory=Word2VecSettings)
    neighbor_count: int = 10
    compute_overlap_matrix: bool = True


class ApproachCSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    model: str = "claude-sonnet-4-5"
    max_abstracts_per_call: int = 40
    mock: bool = False
    summary_focus: str = (
        "How is 'flow' being framed and applied in these abstracts?"
    )


class OutputSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subfolder: str = "drift"
    save_full_word2vec_models: bool = False
    save_per_bin_abstracts: bool = False


class DriftSettings(BaseModel):
    """Top-level settings for the semantic-drift analysis."""

    model_config = ConfigDict(extra="forbid")

    seed_concept: str = "flow"
    related_concepts: list[str] = Field(default_factory=lambda: ["flow_experience", "flow_state", "autotelic"])
    bins: BinsSettings = Field(default_factory=BinsSettings)
    flow_relevance: FlowRelevanceSettings = Field(default_factory=FlowRelevanceSettings)
    approach_a: ApproachASettings = Field(default_factory=ApproachASettings)
    approach_b: ApproachBSettings = Field(default_factory=ApproachBSettings)
    approach_c: ApproachCSettings = Field(default_factory=ApproachCSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "DriftSettings":
        with path.open() as f:
            return cls.model_validate(yaml.safe_load(f))


# =============================================================================
# Result
# =============================================================================


@dataclass
class DriftResult:
    """All artifacts of a single drift analysis run."""

    seed_concept: str
    bin_labels: list[str]                                            # ["1980s", "1990s", ...]
    bin_paper_counts: dict[str, int]                                 # total papers in bin
    bin_flow_paper_counts: dict[str, int]                            # flow-relevant papers in bin
    # Approach A
    centroid_cosine_matrix: pd.DataFrame | None = None               # B × B cosine
    centroid_drift_from_first: pd.Series | None = None               # cosine(bin_i, bin_0)
    # Approach B
    per_bin_neighbors: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    neighborhood_jaccard_matrix: pd.DataFrame | None = None          # B × B Jaccard
    neighbor_evolution_df: pd.DataFrame | None = None                # long-form for streamgraph
    # Approach C
    per_bin_llm_summaries: dict[str, str] = field(default_factory=dict)
    llm_was_mock: bool = False
    # Provenance
    settings: DriftSettings | None = None


# =============================================================================
# DriftAnalyzer
# =============================================================================


class DriftAnalyzer:
    """Reads per-method outputs and runs the three drift approaches.

    Construction:
        DriftAnalyzer(settings, run_dir, processed_dir, run_id)

    Outputs at run_dir / settings.output.subfolder / via save_outputs().
    """

    def __init__(
        self,
        settings: DriftSettings,
        run_dir: Path,
        processed_dir: Path,
        run_id: str,
    ) -> None:
        self.settings = settings
        self.run_dir = Path(run_dir)
        self.processed_dir = Path(processed_dir)
        self.run_id = run_id
        if not self.run_dir.exists():
            raise FileNotFoundError(f"Run directory not found: {self.run_dir}")
        if not self.processed_dir.exists():
            raise FileNotFoundError(f"Processed directory not found: {self.processed_dir}")

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def analyze(self) -> DriftResult:
        """Run all enabled approaches and return the result object."""
        papers_df = self._load_papers_df()
        bin_labels, bin_edges = self._compute_bins()
        papers_df = self._assign_bin(papers_df, bin_edges, bin_labels)

        relevant_mask = self._flow_relevance_mask(papers_df)
        flow_df = papers_df[relevant_mask].copy()

        bin_paper_counts = papers_df.groupby("bin").size().to_dict()
        bin_flow_paper_counts = flow_df.groupby("bin").size().to_dict()

        logger.info(
            "Time bins: %s. Total papers per bin: %s. Flow-relevant per bin: %s",
            bin_labels,
            {b: bin_paper_counts.get(b, 0) for b in bin_labels},
            {b: bin_flow_paper_counts.get(b, 0) for b in bin_labels},
        )

        result = DriftResult(
            seed_concept=self.settings.seed_concept,
            bin_labels=bin_labels,
            bin_paper_counts={b: int(bin_paper_counts.get(b, 0)) for b in bin_labels},
            bin_flow_paper_counts={b: int(bin_flow_paper_counts.get(b, 0)) for b in bin_labels},
            settings=self.settings,
        )

        if self.settings.approach_a.enabled:
            self._run_approach_a(result, flow_df, bin_labels)
        if self.settings.approach_b.enabled:
            self._run_approach_b(result, papers_df, bin_labels)
        if self.settings.approach_c.enabled:
            self._run_approach_c(result, flow_df, bin_labels)

        return result

    # ------------------------------------------------------------------
    # Data loading + binning
    # ------------------------------------------------------------------

    def _load_papers_df(self) -> pd.DataFrame:
        """Load per-paper metadata: uid, year, abstract."""
        path = self.processed_dir / f"papers_{self.run_id}.parquet"
        df = pd.read_parquet(path)
        if "uid" not in df.columns or "year" not in df.columns:
            raise ValueError(f"papers parquet missing uid/year: columns={list(df.columns)}")
        df = df[df["year"].notna()].copy()
        df["year"] = df["year"].astype(int)
        return df

    def _compute_bins(self) -> tuple[list[str], list[int]]:
        """Compute (bin_labels, bin_edges) per settings.bins."""
        bs = self.settings.bins
        if bs.type == "decade":
            edges = list(range(bs.start_year, bs.end_year + 1, 10))
            labels = [f"{e}s" for e in edges[:-1]]
        elif bs.type == "five_year":
            edges = list(range(bs.start_year, bs.end_year + 1, 5))
            labels = [f"{edges[i]}-{edges[i+1]-1}" for i in range(len(edges) - 1)]
        else:  # custom
            edges = list(bs.custom_edges)
            labels = [f"{edges[i]}-{edges[i+1]-1}" for i in range(len(edges) - 1)]
        return labels, edges

    @staticmethod
    def _assign_bin(
        papers_df: pd.DataFrame, edges: list[int], labels: list[str]
    ) -> pd.DataFrame:
        """Tag each paper with its bin label. Papers outside the range are dropped."""
        # pd.cut is right-exclusive by default which matches our edges semantics.
        bins = pd.cut(
            papers_df["year"], bins=edges, labels=labels,
            right=False, include_lowest=True,
        )
        out = papers_df.copy()
        out["bin"] = bins
        return out.dropna(subset=["bin"])

    # ------------------------------------------------------------------
    # Flow relevance filter
    # ------------------------------------------------------------------

    def _flow_relevance_mask(self, papers_df: pd.DataFrame) -> pd.Series:
        """Boolean per-paper mask: True = flow-relevant."""
        s = self.settings.flow_relevance
        if s.strategy == "all":
            return pd.Series(True, index=papers_df.index)
        if s.strategy == "abstract_mention":
            terms = [self.settings.seed_concept, *self.settings.related_concepts]
            pattern = "|".join(t.replace("_", " ").lower() for t in terms)
            return papers_df["abstract"].fillna("").str.lower().str.contains(pattern)
        if s.strategy == "bertopic_topic_membership":
            return self._bertopic_flow_membership(papers_df)
        raise ValueError(f"Unknown flow_relevance strategy: {s.strategy}")

    def _bertopic_flow_membership(self, papers_df: pd.DataFrame) -> pd.Series:
        """Find BERTopic topics whose top-N words contain any flow keyword,
        then return True for papers assigned to one of those topics."""
        flow_topics = self._identify_flow_topics()
        logger.info("Identified %d flow-themed BERTopic topics: %s",
                    len(flow_topics), sorted(flow_topics))
        doc_topics = pd.read_parquet(self.run_dir / "bertopic" / "doc_topics.parquet")
        topic_lookup = dict(zip(doc_topics["uid"], doc_topics["topic_id"]))
        return papers_df["uid"].map(topic_lookup).isin(flow_topics)

    def _identify_flow_topics(self) -> set[int]:
        """Topic IDs whose top-N c-TF-IDF words contain any flow keyword."""
        path = self.run_dir / "bertopic" / "topic_keywords.json"
        kw = json.loads(path.read_text())
        keyword_set = {k.lower() for k in self.settings.flow_relevance.keyword_match}
        top_n = self.settings.flow_relevance.top_n_words
        out: set[int] = set()
        for topic_id_str, entry in kw.items():
            topic_id = int(topic_id_str)
            if topic_id == -1:
                continue  # outlier topic
            top_words = entry["keywords"][:top_n] if isinstance(entry, dict) else entry[:top_n]
            if any(w.lower() in keyword_set for w in top_words):
                out.add(topic_id)
        return out

    # ------------------------------------------------------------------
    # Approach A — SPECTER centroid trajectory
    # ------------------------------------------------------------------

    def _run_approach_a(
        self, result: DriftResult, flow_df: pd.DataFrame, bin_labels: list[str]
    ) -> None:
        logger.info("Approach A: SPECTER centroid trajectory …")
        embeddings, uid_to_idx = self._load_specter_embeddings()
        min_papers = self.settings.approach_a.min_papers_per_bin

        bin_centroids: dict[str, np.ndarray] = {}
        for bin_label in bin_labels:
            bin_papers = flow_df[flow_df["bin"] == bin_label]
            valid_idx = [uid_to_idx[u] for u in bin_papers["uid"] if u in uid_to_idx]
            if len(valid_idx) < min_papers:
                logger.warning("  bin %s has only %d flow papers in embedding cache, "
                               "below min_papers_per_bin=%d — skipped",
                               bin_label, len(valid_idx), min_papers)
                continue
            bin_centroids[bin_label] = embeddings[valid_idx].mean(axis=0)

        valid_bins = list(bin_centroids.keys())
        if len(valid_bins) < 2:
            logger.warning("Approach A needs ≥2 valid bins, got %d — skipping",
                           len(valid_bins))
            return

        # Pairwise cosine
        centroid_matrix = np.stack([bin_centroids[b] for b in valid_bins])
        norms = np.linalg.norm(centroid_matrix, axis=1, keepdims=True)
        normed = centroid_matrix / np.maximum(norms, 1e-12)
        cos = normed @ normed.T
        result.centroid_cosine_matrix = pd.DataFrame(
            cos, index=valid_bins, columns=valid_bins,
        )
        result.centroid_drift_from_first = pd.Series(
            cos[0, :], index=valid_bins, name="cosine_to_first_bin",
        )
        logger.info("  centroid cosine to first bin: %s",
                    {b: round(float(v), 3) for b, v in result.centroid_drift_from_first.items()})

    def _load_specter_embeddings(self) -> tuple[np.ndarray, dict[str, int]]:
        """Load cached SPECTER embeddings + uid→index map.

        The persisted meta (embeddings_specter.meta.json) only records the
        embedding shape and a uid-list hash, not the uid order. We
        reconstruct the uid order from ProcessedCorpus the same way
        BERTopicModel.fit does: iterate corpus.papers in order, keep those
        with non-empty abstracts.
        """
        from src.ingestion.base import ProcessedCorpus

        emb_path = self.processed_dir / "embeddings_specter.npy"
        embeddings = np.load(emb_path)
        corpus = ProcessedCorpus.load(self.run_id, self.processed_dir)
        ordered_uids = [p.uid for p in corpus.papers if p.abstract]
        if len(ordered_uids) != embeddings.shape[0]:
            raise ValueError(
                f"Embedding count {embeddings.shape[0]} ≠ corpus papers-with-abstract "
                f"count {len(ordered_uids)}. The embedding cache may be stale; "
                f"regenerate by re-running the BERTopic track."
            )
        return embeddings, {u: i for i, u in enumerate(ordered_uids)}

    # ------------------------------------------------------------------
    # Approach B — diachronic Word2Vec
    # ------------------------------------------------------------------

    def _run_approach_b(
        self, result: DriftResult, papers_df: pd.DataFrame, bin_labels: list[str]
    ) -> None:
        logger.info("Approach B: diachronic Word2Vec …")
        from gensim.models import Word2Vec  # local import — heavy

        tokenized = self._load_tokenized_docs()
        w2v_settings = self.settings.approach_b.word2vec
        min_docs = self.settings.approach_b.min_docs_per_bin

        per_bin_neighbors: dict[str, list[tuple[str, float]]] = {}
        per_bin_neighbor_sets: dict[str, set[str]] = {}

        for bin_label in bin_labels:
            bin_uids = papers_df.loc[papers_df["bin"] == bin_label, "uid"].tolist()
            bin_docs = [tokenized[u] for u in bin_uids if u in tokenized]
            if len(bin_docs) < min_docs:
                logger.warning("  bin %s has only %d tokenized docs, "
                               "below min_docs_per_bin=%d — skipped",
                               bin_label, len(bin_docs), min_docs)
                continue

            model = Word2Vec(
                sentences=bin_docs,
                vector_size=w2v_settings.vector_size,
                window=w2v_settings.window,
                min_count=w2v_settings.min_count,
                workers=w2v_settings.workers,
                epochs=w2v_settings.epochs,
                sg=w2v_settings.sg,
                seed=self.settings.seed,
            )

            seed = self.settings.seed_concept
            if seed not in model.wv:
                logger.warning("  bin %s: seed concept %r not in W2V vocabulary "
                               "(min_count=%d) — bin skipped",
                               bin_label, seed, w2v_settings.min_count)
                continue

            neighbors = model.wv.most_similar(seed, topn=self.settings.approach_b.neighbor_count)
            per_bin_neighbors[bin_label] = neighbors
            per_bin_neighbor_sets[bin_label] = {w for w, _ in neighbors}
            logger.info("  bin %s: top neighbors of %r → %s",
                        bin_label, seed, [w for w, _ in neighbors])

        result.per_bin_neighbors = per_bin_neighbors

        if self.settings.approach_b.compute_overlap_matrix and len(per_bin_neighbor_sets) >= 2:
            valid_bins = list(per_bin_neighbor_sets.keys())
            n = len(valid_bins)
            jaccard = np.zeros((n, n))
            for i, b1 in enumerate(valid_bins):
                for j, b2 in enumerate(valid_bins):
                    jaccard[i, j] = _jaccard(per_bin_neighbor_sets[b1], per_bin_neighbor_sets[b2])
            result.neighborhood_jaccard_matrix = pd.DataFrame(
                jaccard, index=valid_bins, columns=valid_bins,
            )

        result.neighbor_evolution_df = self._build_neighbor_evolution_df(per_bin_neighbors)

    def _load_tokenized_docs(self) -> dict[str, list[str]]:
        """Per-paper tokenized abstracts (gensim simple_preprocess at ingestion)."""
        path = self.processed_dir / f"tokenized_{self.run_id}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _build_neighbor_evolution_df(
        per_bin_neighbors: dict[str, list[tuple[str, float]]]
    ) -> pd.DataFrame:
        """Long-form (bin, neighbor, similarity, rank) — feeds the streamgraph."""
        rows = []
        for bin_label, nbrs in per_bin_neighbors.items():
            for rank, (word, sim) in enumerate(nbrs):
                rows.append({
                    "bin": bin_label,
                    "neighbor": word,
                    "similarity": sim,
                    "rank": rank,
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Approach C — LLM per-bin framing summary
    # ------------------------------------------------------------------

    def _run_approach_c(
        self, result: DriftResult, flow_df: pd.DataFrame, bin_labels: list[str]
    ) -> None:
        logger.info("Approach C: LLM per-bin framing summary …")
        use_mock = self.settings.approach_c.mock or not os.environ.get("ANTHROPIC_API_KEY")
        result.llm_was_mock = use_mock
        if use_mock:
            logger.info("  (mock mode: ANTHROPIC_API_KEY not set or mock=true in config)")

        for bin_label in bin_labels:
            bin_papers = flow_df[flow_df["bin"] == bin_label]
            if bin_papers.empty:
                continue
            abstracts = (
                bin_papers.sample(
                    n=min(len(bin_papers), self.settings.approach_c.max_abstracts_per_call),
                    random_state=self.settings.seed,
                )
                .get("abstract", pd.Series(dtype=str))
                .dropna()
                .tolist()
            )
            if not abstracts:
                continue

            if use_mock:
                summary = self._mock_summary(bin_label, abstracts)
            else:
                summary = self._real_llm_summary(bin_label, abstracts)
            result.per_bin_llm_summaries[bin_label] = summary

    def _mock_summary(self, bin_label: str, abstracts: list[str]) -> str:
        """Deterministic stub: names the bin, paper count, and a hash-derived
        fingerprint of the abstract content. Useful for testing the pipeline
        without API spend."""
        h = hashlib.sha256(("|".join(abstracts)).encode("utf-8")).hexdigest()[:8]
        return (
            f"[MOCK SUMMARY for {bin_label}] {len(abstracts)} abstracts sampled. "
            f"Content fingerprint sha256[:8] = {h}. "
            f"Real LLM summary would describe how '{self.settings.seed_concept}' "
            f"is framed in these abstracts. Set ANTHROPIC_API_KEY and "
            f"approach_c.mock=false in drift.yaml to enable."
        )

    def _real_llm_summary(self, bin_label: str, abstracts: list[str]) -> str:
        """Call Anthropic API for a per-bin framing summary."""
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        joined = "\n\n---\n\n".join(f"[Paper {i+1}] {a}" for i, a in enumerate(abstracts))
        prompt = (
            f"You are summarizing how the concept '{self.settings.seed_concept}' "
            f"is being framed in academic abstracts from the {bin_label}.\n\n"
            f"{self.settings.approach_c.summary_focus}\n\n"
            f"Produce a single concise paragraph (≤180 words). Do not list the "
            f"abstracts; synthesize. Cite paper numbers in [brackets] only when "
            f"making a specific claim.\n\n"
            f"ABSTRACTS:\n\n{joined}"
        )
        resp = client.messages.create(
            model=self.settings.approach_c.model,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        # Anthropic SDK content is a list of TextBlock objects.
        return "".join(block.text for block in resp.content if hasattr(block, "text"))


# =============================================================================
# Helpers
# =============================================================================


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard index between two sets; 1.0 if both empty."""
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


# =============================================================================
# Save outputs
# =============================================================================


def save_outputs(result: DriftResult, out_dir: Path) -> None:
    """Persist all drift artifacts.

    Layout:
      bin_counts.csv                       (bin, total_papers, flow_papers)
      approach_a/centroid_cosine.csv       (B × B)
      approach_a/drift_from_first.csv      (bin, cosine_to_first_bin)
      approach_b/per_bin_neighbors.csv     (bin, neighbor, similarity, rank)
      approach_b/neighborhood_jaccard.csv  (B × B)
      approach_c/per_bin_summaries.md      (one section per bin)
      drift_summary.json                   (headline numbers)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-bin counts
    pd.DataFrame({
        "bin": result.bin_labels,
        "total_papers": [result.bin_paper_counts.get(b, 0) for b in result.bin_labels],
        "flow_papers": [result.bin_flow_paper_counts.get(b, 0) for b in result.bin_labels],
    }).to_csv(out_dir / "bin_counts.csv", index=False)

    # Approach A
    if result.centroid_cosine_matrix is not None:
        a_dir = out_dir / "approach_a"
        a_dir.mkdir(exist_ok=True)
        result.centroid_cosine_matrix.to_csv(a_dir / "centroid_cosine.csv")
        if result.centroid_drift_from_first is not None:
            result.centroid_drift_from_first.to_csv(a_dir / "drift_from_first.csv")

    # Approach B
    if result.per_bin_neighbors:
        b_dir = out_dir / "approach_b"
        b_dir.mkdir(exist_ok=True)
        if result.neighbor_evolution_df is not None:
            result.neighbor_evolution_df.to_csv(
                b_dir / "per_bin_neighbors.csv", index=False
            )
        if result.neighborhood_jaccard_matrix is not None:
            result.neighborhood_jaccard_matrix.to_csv(b_dir / "neighborhood_jaccard.csv")

    # Approach C
    if result.per_bin_llm_summaries:
        c_dir = out_dir / "approach_c"
        c_dir.mkdir(exist_ok=True)
        md_lines = [f"# LLM framing summaries — '{result.seed_concept}' by decade", ""]
        md_lines.append(
            f"*Generated with mock={result.llm_was_mock}; "
            f"set ANTHROPIC_API_KEY + approach_c.mock=false to use real Claude.*"
        )
        md_lines.append("")
        for bin_label in result.bin_labels:
            summary = result.per_bin_llm_summaries.get(bin_label)
            if summary:
                md_lines.append(f"## {bin_label}")
                md_lines.append("")
                md_lines.append(summary)
                md_lines.append("")
        (c_dir / "per_bin_summaries.md").write_text("\n".join(md_lines))

    # Summary
    summary = _build_summary(result)
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Drift outputs written to %s", out_dir)


def _build_summary(result: DriftResult) -> dict:
    """Headline numbers for the methodology paper."""
    out: dict = {
        "seed_concept": result.seed_concept,
        "bin_labels": result.bin_labels,
        "bin_paper_counts": result.bin_paper_counts,
        "bin_flow_paper_counts": result.bin_flow_paper_counts,
    }
    if result.centroid_drift_from_first is not None:
        out["approach_a"] = {
            "cosine_to_first_bin": result.centroid_drift_from_first.to_dict(),
            "max_drift_from_first": float(1.0 - result.centroid_drift_from_first.min()),
            "drifted_bin": str(result.centroid_drift_from_first.idxmin()),
        }
    if result.per_bin_neighbors:
        # Stable-neighbor analysis: which words appear in every bin?
        all_neighbor_sets = [{w for w, _ in v} for v in result.per_bin_neighbors.values()]
        stable = set.intersection(*all_neighbor_sets) if all_neighbor_sets else set()
        # Counter across bins to find most-persistent neighbors
        counts = Counter()
        for s in all_neighbor_sets:
            for w in s:
                counts[w] += 1
        out["approach_b"] = {
            "bins_with_word2vec": list(result.per_bin_neighbors.keys()),
            "stable_neighbors_all_bins": sorted(stable),
            "most_persistent_neighbors_top10": counts.most_common(10),
        }
    if result.per_bin_llm_summaries:
        out["approach_c"] = {
            "bins_with_summary": list(result.per_bin_llm_summaries.keys()),
            "mock_mode": result.llm_was_mock,
        }
    return out
