"""Cross-method consensus topic modeling.

Meta-clusters papers using Evidence Accumulation Clustering (Fred & Jain 2005)
over the per-paper hard assignments produced by the four parallel tracks
(Track A cooccurrence, Track B BERTopic, Track C classical LDA + NMF).
Produces both a HARD consensus (argmax per method, classical EAC formalism)
and a SOFT consensus (Punera & Ghosh 2008 — distribution-based co-association).

Pipeline:
  1. Load per-method assignments from data/outputs/{run_id}/.
  2. Build a pairwise co-association matrix A[i,j] = mean(1[i,j same cluster under method m])
     for HARD; or A[i,j] = mean(<p_i^m, p_j^m>) for SOFT.
  3. Hierarchical agglomerative clustering on distance D = 1 - A → dendrogram.
  4. Cut the dendrogram (silhouette-optimal K for the demonstration run; the full
     dendrogram is preserved for the dashboard).
  5. Identify boundary papers (low agreement with their consensus cluster).
  6. Compute pairwise Adjusted Mutual Information between methods.

Soft caveat: the persisted per-method `doc_topics.parquet` files only carry the
primary topic's probability, not the full distribution. The soft path uses a
smoothed-one-hot approximation: mass `topic_prob` on the assigned topic, the
remaining `1 - topic_prob` distributed uniformly over the other topics. This
preserves assignment-confidence information without requiring a refit. For a
proper full-distribution soft consensus, the per-method modules would need to
persist the full document-topic matrix.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

logger = logging.getLogger(__name__)

# Methods we know how to consume; order is the canonical column order in outputs.
SUPPORTED_METHODS = ("cooccurrence", "bertopic", "nmf", "lda", "lsa")


# =============================================================================
# Settings (Pydantic, extra='forbid' so YAML typos fail loudly)
# =============================================================================


class MethodSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cooccurrence: bool = True
    bertopic: bool = True
    nmf: bool = True
    lda: bool = True
    lsa: bool = False


class HardConsensusSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True


class SoftConsensusSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    similarity: Literal["inner_product", "cosine", "bhattacharyya"] = "inner_product"


class LinkageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: Literal["average", "ward", "complete", "single"] = "average"


class CutSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["silhouette", "fixed_k", "match_method"] = "silhouette"
    silhouette_k_range: list[int] = Field(default_factory=lambda: [3, 40])
    demonstration_k: list[int] = Field(default_factory=lambda: [5, 8, 14, 23])
    fixed_k: int = 14
    match_method_name: str = "bertopic"


class BoundarySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agreement_threshold: float = 0.5


class PairwiseSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric: Literal["adjusted_mutual_info"] = "adjusted_mutual_info"


class OutputSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subfolder: str = "consensus"
    save_full_matrices: bool = True


class ConsensusSettings(BaseModel):
    """Top-level settings for the consensus track."""

    model_config = ConfigDict(extra="forbid")

    methods: MethodSelection = Field(default_factory=MethodSelection)
    bertopic_outliers: Literal["own_cluster", "exclude", "nearest"] = "own_cluster"
    cooccurrence_handling: Literal["primary_community", "exclude_unassigned"] = "primary_community"
    hard_consensus: HardConsensusSettings = Field(default_factory=HardConsensusSettings)
    soft_consensus: SoftConsensusSettings = Field(default_factory=SoftConsensusSettings)
    linkage: LinkageSettings = Field(default_factory=LinkageSettings)
    cut: CutSettings = Field(default_factory=CutSettings)
    boundary: BoundarySettings = Field(default_factory=BoundarySettings)
    pairwise: PairwiseSettings = Field(default_factory=PairwiseSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "ConsensusSettings":
        """Load from a YAML file (uses yaml.safe_load)."""
        with path.open() as f:
            return cls.model_validate(yaml.safe_load(f))


# =============================================================================
# Result
# =============================================================================


@dataclass
class ConsensusResult:
    """All artefacts of a single consensus run.

    The two variants (hard / soft) are kept side by side; either can be absent
    if disabled in settings.
    """

    paper_uids: list[str]
    methods: list[str]                                  # methods actually used (after filtering)
    # Hard
    hard_co_association: np.ndarray | None              # N × N, ∈ [0, 1]
    hard_dendrogram_z: np.ndarray | None                # scipy linkage matrix (N-1, 4)
    hard_partition_auto: np.ndarray | None              # cluster IDs at silhouette-K, shape (N,)
    hard_partitions_demo: dict[int, np.ndarray] = field(default_factory=dict)
    hard_k_auto: int | None = None
    hard_silhouette_score: float | None = None
    # Soft
    soft_co_association: np.ndarray | None = None
    soft_dendrogram_z: np.ndarray | None = None
    soft_partition_auto: np.ndarray | None = None
    soft_partitions_demo: dict[int, np.ndarray] = field(default_factory=dict)
    soft_k_auto: int | None = None
    soft_silhouette_score: float | None = None
    # Cross-method analytics
    pairwise_ami: pd.DataFrame | None = None            # M × M Adjusted MI matrix
    boundary_df: pd.DataFrame | None = None             # uid, modal_cluster, agreement, is_boundary
    # Provenance
    settings: ConsensusSettings | None = None


# =============================================================================
# ConsensusBuilder
# =============================================================================


class ConsensusBuilder:
    """Reads per-method outputs from data/outputs/{run_id}/ and builds the
    consensus partition.

    Design choices:
      - Hard assignments come from the per-method papers.csv files; the
        all_methods_papers.csv aggregate could also be used but the per-method
        files are the source of truth for the IDs.
      - Soft distributions are reconstructed via smoothed one-hot (see module
        docstring). For cooccurrence we cannot do soft (no per-community concept
        counts in the persisted papers.csv); cooc contributes as one-hot to both
        hard and soft.
    """

    def __init__(self, settings: ConsensusSettings, run_dir: Path) -> None:
        self.settings = settings
        self.run_dir = Path(run_dir)
        if not self.run_dir.exists():
            raise FileNotFoundError(f"Run directory not found: {self.run_dir}")

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def build(self) -> ConsensusResult:
        """Run the full consensus pipeline and return the result object."""
        methods = self._active_methods()
        if len(methods) < 2:
            raise ValueError(
                f"Consensus needs ≥2 methods; got {methods}. "
                f"Adjust the `methods` section in config/models/consensus.yaml."
            )
        logger.info("Building consensus over %d methods: %s", len(methods), methods)

        hard = self._load_hard_assignments(methods)
        uids = hard["uid"].tolist()
        logger.info("Loaded %d papers × %d methods", len(uids), len(methods))

        result = ConsensusResult(
            paper_uids=uids,
            methods=methods,
            hard_co_association=None,
            hard_dendrogram_z=None,
            hard_partition_auto=None,
            settings=self.settings,
        )

        result.pairwise_ami = self._pairwise_ami(hard, methods)
        logger.info("Pairwise AMI computed (mean off-diagonal = %.3f)",
                    _mean_off_diagonal(result.pairwise_ami.to_numpy()))

        if self.settings.hard_consensus.enabled:
            self._run_hard_pipeline(result, hard, methods)
        if self.settings.soft_consensus.enabled:
            self._run_soft_pipeline(result, methods, uids)

        self._compute_boundary_papers(result, uids)
        return result

    def _run_hard_pipeline(
        self, result: ConsensusResult, hard: pd.DataFrame, methods: list[str]
    ) -> None:
        """Build the HARD co-association matrix, dendrogram, and partitions."""
        logger.info("Running HARD consensus pipeline …")
        a = self._hard_co_association(hard, methods)
        z = self._cluster(a)
        k_auto, sil = self._pick_k(z, a)
        result.hard_co_association = a
        result.hard_dendrogram_z = z
        result.hard_k_auto = k_auto
        result.hard_silhouette_score = sil
        result.hard_partition_auto = _cut(z, k_auto)
        result.hard_partitions_demo = self._demo_partitions(z, a.shape[0])
        logger.info("  HARD K_auto = %d (silhouette = %.3f)", k_auto, sil)

    def _run_soft_pipeline(
        self, result: ConsensusResult, methods: list[str], uids: list[str]
    ) -> None:
        """Build the SOFT co-association matrix, dendrogram, and partitions."""
        logger.info("Running SOFT consensus pipeline …")
        soft_dists = self._load_soft_distributions(methods, uids)
        a = self._soft_co_association(soft_dists)
        z = self._cluster(a)
        k_auto, sil = self._pick_k(z, a)
        result.soft_co_association = a
        result.soft_dendrogram_z = z
        result.soft_k_auto = k_auto
        result.soft_silhouette_score = sil
        result.soft_partition_auto = _cut(z, k_auto)
        result.soft_partitions_demo = self._demo_partitions(z, a.shape[0])
        logger.info("  SOFT K_auto = %d (silhouette = %.3f)", k_auto, sil)

    def _demo_partitions(self, z: np.ndarray, n: int) -> dict[int, np.ndarray]:
        """Cut the dendrogram at each K in cut.demonstration_k that is valid."""
        return {
            k: _cut(z, k)
            for k in self.settings.cut.demonstration_k
            if 2 <= k <= n - 1
        }

    def _compute_boundary_papers(
        self, result: ConsensusResult, uids: list[str]
    ) -> None:
        """Identify boundary papers off whichever variant is enabled (prefer hard)."""
        partition = result.hard_partition_auto if result.hard_partition_auto is not None else result.soft_partition_auto
        a = result.hard_co_association if result.hard_co_association is not None else result.soft_co_association
        if partition is None or a is None:
            return
        result.boundary_df = self._boundary_papers(uids, partition, a)
        n_boundary = int(result.boundary_df["is_boundary"].sum())
        logger.info("  Boundary papers (agreement < %.2f): %d of %d (%.1f%%)",
                    self.settings.boundary.agreement_threshold,
                    n_boundary, len(uids), 100 * n_boundary / len(uids))

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _active_methods(self) -> list[str]:
        m = self.settings.methods
        return [
            name for name in SUPPORTED_METHODS
            if getattr(m, name)
        ]

    def _load_hard_assignments(self, methods: list[str]) -> pd.DataFrame:
        """Build a (n_papers × n_methods) DataFrame of cluster IDs."""
        merged: pd.DataFrame | None = None
        for method in methods:
            df = self._load_method_hard(method)
            if merged is None:
                merged = df
            else:
                merged = merged.merge(df, on="uid", how="inner")
        assert merged is not None
        merged = merged.dropna(subset=[f"{m}_cluster" for m in methods])
        # Cast cluster IDs to int (already are, but defensive).
        for m in methods:
            merged[f"{m}_cluster"] = merged[f"{m}_cluster"].astype(int)
        return merged

    def _load_method_hard(self, method: str) -> pd.DataFrame:
        """Per-method papers.csv → uid + {method}_cluster."""
        if method == "cooccurrence":
            df = pd.read_csv(self.run_dir / "cooccurrence" / "papers.csv")
            # primary_community_id is float (some papers have no community → NaN);
            # we keep NaN if cooccurrence_handling == 'exclude_unassigned'.
            if self.settings.cooccurrence_handling == "exclude_unassigned":
                df = df.dropna(subset=["primary_community_id"])
            else:
                # Reserve cluster ID -2 for unassigned (avoids collision with
                # BERTopic's -1 outlier convention).
                df["primary_community_id"] = df["primary_community_id"].fillna(-2)
            out = df[["uid", "primary_community_id"]].rename(
                columns={"primary_community_id": "cooccurrence_cluster"}
            )
            return out

        if method == "bertopic":
            df = pd.read_parquet(self.run_dir / "bertopic" / "doc_topics.parquet")
            if self.settings.bertopic_outliers == "exclude":
                df = df[~df["is_outlier"]]
            elif self.settings.bertopic_outliers == "nearest":
                # The persisted topic_id is already post reduce_outliers; for
                # 'nearest' we'd need the full probability matrix. Without it
                # we fall back to own_cluster behaviour with a logged warning.
                logger.warning(
                    "bertopic_outliers='nearest' requires the full topic-probability "
                    "matrix which is not persisted; falling back to 'own_cluster'."
                )
            return df[["uid", "topic_id"]].rename(columns={"topic_id": "bertopic_cluster"})

        if method in {"nmf", "lda", "lsa"}:
            df = pd.read_parquet(self.run_dir / "classical" / f"{method}_doc_topics.parquet")
            return df[["uid", "topic_id"]].rename(columns={"topic_id": f"{method}_cluster"})

        raise ValueError(f"Unsupported method: {method}")

    def _load_soft_distributions(
        self, methods: list[str], uids: list[str]
    ) -> dict[str, np.ndarray]:
        """For each method, build an (N × K_m) probability matrix.

        Uses smoothed one-hot per the module docstring caveat:
            p_i[k_primary] = topic_prob
            p_i[k_other]   = (1 - topic_prob) / (K_m - 1)
        Cooccurrence and any method without a probability is a true one-hot.
        """
        uid_to_idx = {u: i for i, u in enumerate(uids)}
        return {
            method: self._build_soft_matrix_for_method(method, uid_to_idx)
            for method in methods
        }

    def _build_soft_matrix_for_method(
        self, method: str, uid_to_idx: dict[str, int]
    ) -> np.ndarray:
        """Smoothed-one-hot probability matrix for a single method."""
        hard_df = self._load_method_hard(method)
        hard_df = hard_df[hard_df["uid"].isin(uid_to_idx)]
        cluster_col = f"{method}_cluster"
        unique_clusters = sorted(int(c) for c in hard_df[cluster_col].unique())
        if not unique_clusters:
            raise ValueError(f"Method {method!r} has no clusters")

        cluster_to_idx = {c: i for i, c in enumerate(unique_clusters)}
        k_m = len(unique_clusters)
        prob_lookup = self._load_method_probabilities(method)

        prob_matrix = np.zeros((len(uid_to_idx), k_m), dtype=np.float32)
        for _, row in hard_df.iterrows():
            i = uid_to_idx[row["uid"]]
            k_primary = cluster_to_idx[int(row[cluster_col])]
            p_primary = self._lookup_prob(prob_lookup, row["uid"])
            prob_matrix[i] = _smoothed_one_hot(k_m, k_primary, p_primary)
        return prob_matrix

    @staticmethod
    def _lookup_prob(prob_lookup: dict[str, float] | None, uid: str) -> float:
        """Bounded primary-topic probability lookup; 1.0 fallback for one-hot methods."""
        if prob_lookup is None or uid not in prob_lookup:
            return 1.0
        return max(0.0, min(1.0, float(prob_lookup[uid])))

    def _load_method_probabilities(self, method: str) -> dict[str, float] | None:
        """uid → primary-topic probability, or None if not applicable (cooc)."""
        if method == "cooccurrence":
            return None
        if method == "bertopic":
            df = pd.read_parquet(self.run_dir / "bertopic" / "doc_topics.parquet")
            return dict(zip(df["uid"], df["topic_probability"].fillna(1.0)))
        if method in {"nmf", "lda", "lsa"}:
            df = pd.read_parquet(self.run_dir / "classical" / f"{method}_doc_topics.parquet")
            return dict(zip(df["uid"], df["topic_prob"].fillna(1.0)))
        return None

    # ------------------------------------------------------------------
    # Co-association matrices
    # ------------------------------------------------------------------

    def _hard_co_association(
        self, hard: pd.DataFrame, methods: list[str]
    ) -> np.ndarray:
        """A[i,j] = mean over methods of 1[i,j in same cluster].

        Implementation: for each method, compute the (N × N) boolean equality
        matrix from the label vector, then average.
        """
        n = len(hard)
        a = np.zeros((n, n), dtype=np.float32)
        for method in methods:
            labels = hard[f"{method}_cluster"].to_numpy()
            # Broadcasting equality is the textbook EAC formulation.
            same = (labels[:, None] == labels[None, :]).astype(np.float32)
            a += same
        a /= len(methods)
        np.fill_diagonal(a, 1.0)
        return a

    def _soft_co_association(
        self, soft_dists: dict[str, np.ndarray]
    ) -> np.ndarray:
        """A[i,j] = mean over methods of similarity(p_i^m, p_j^m).

        Per-method similarity options (see ConsensusSettings.soft_consensus):
          - inner_product: <p_i, p_j> — P(same topic under method m) in expectation
          - cosine:        <p_i, p_j> / (||p_i||·||p_j||) — geometry of the dist
          - bhattacharyya: Σ_k sqrt(p_i[k]·p_j[k]) — robust to long-tail distributions
        """
        sim_kind = self.settings.soft_consensus.similarity
        first_method = next(iter(soft_dists.values()))
        n = first_method.shape[0]
        a = np.zeros((n, n), dtype=np.float32)
        for method, p in soft_dists.items():
            a += _pairwise_similarity(p, sim_kind)
        a /= len(soft_dists)
        np.fill_diagonal(a, 1.0)
        # Clip — numerical noise can push slightly outside [0,1].
        return np.clip(a, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Clustering on D = 1 - A
    # ------------------------------------------------------------------

    def _cluster(self, a: np.ndarray) -> np.ndarray:
        """Hierarchical agglomerative clustering. Returns scipy linkage Z."""
        d = 1.0 - a
        np.fill_diagonal(d, 0.0)
        # Symmetrise (numerical noise can leave it slightly asymmetric).
        d = (d + d.T) / 2.0
        condensed = squareform(d, checks=False)
        method = self.settings.linkage.method
        if method == "ward":
            # Ward expects Euclidean-like distances; pass condensed and let
            # scipy handle the geometry. Defensible because A is positive
            # semi-definite-like by construction.
            z = linkage(condensed, method="ward")
        else:
            z = linkage(condensed, method=method)
        return z

    def _pick_k(
        self, z: np.ndarray, a: np.ndarray
    ) -> tuple[int, float]:
        """Pick K maximizing silhouette score on D = 1 - A.

        Silhouette in [-1, 1] — higher is better. Computed over the K range
        configured in CutSettings.silhouette_k_range.
        """
        if self.settings.cut.strategy == "fixed_k":
            k = self.settings.cut.fixed_k
            sil = _silhouette_at_k(z, a, k)
            return k, sil
        if self.settings.cut.strategy == "match_method":
            # Caller should override silhouette in build() if needed; here we
            # use the configured fallback K.
            k = self.settings.cut.fixed_k
            sil = _silhouette_at_k(z, a, k)
            return k, sil

        # Default: silhouette over the configured range.
        k_low, k_high = self.settings.cut.silhouette_k_range
        n = a.shape[0]
        k_high = min(k_high, n - 1)
        best_k, best_sil = k_low, -1.0
        for k in range(k_low, k_high + 1):
            sil = _silhouette_at_k(z, a, k)
            if sil > best_sil:
                best_k, best_sil = k, sil
        return best_k, best_sil

    # ------------------------------------------------------------------
    # Pairwise AMI
    # ------------------------------------------------------------------

    def _pairwise_ami(self, hard: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
        """M × M matrix of Adjusted Mutual Information between method-pairs."""
        m = len(methods)
        mat = np.zeros((m, m))
        for i, mi in enumerate(methods):
            li = hard[f"{mi}_cluster"].to_numpy()
            for j, mj in enumerate(methods):
                if i == j:
                    mat[i, j] = 1.0
                else:
                    lj = hard[f"{mj}_cluster"].to_numpy()
                    mat[i, j] = adjusted_mutual_info_score(li, lj)
        return pd.DataFrame(mat, index=methods, columns=methods)

    # ------------------------------------------------------------------
    # Boundary papers
    # ------------------------------------------------------------------

    def _boundary_papers(
        self, uids: list[str], partition: np.ndarray, a: np.ndarray
    ) -> pd.DataFrame:
        """A paper's agreement score is the mean co-association with the other
        members of its consensus cluster. Low score = boundary paper.

        Singletons (a consensus cluster of one paper) use mean co-association
        with the *rest of the corpus* rather than vacuously scoring 1.0 — a
        paper that agrees with no other paper IS a boundary paper, even if
        EAC put it in its own cluster.
        """
        n = len(uids)
        scores = np.zeros(n)
        for cluster_id in np.unique(partition):
            members = np.nonzero(partition == cluster_id)[0]
            if len(members) == 1:
                idx = int(members[0])
                others = np.delete(np.arange(n), idx)
                scores[idx] = float(a[idx, others].mean()) if n > 1 else 0.0
                continue
            sub = a[np.ix_(members, members)]
            np.fill_diagonal(sub, np.nan)
            scores[members] = np.nanmean(sub, axis=1)

        df = pd.DataFrame({
            "uid": uids,
            "consensus_cluster": partition,
            "agreement_score": scores,
            "is_boundary": scores < self.settings.boundary.agreement_threshold,
        })
        return df.sort_values("agreement_score").reset_index(drop=True)


# =============================================================================
# Helpers
# =============================================================================


def _smoothed_one_hot(k: int, primary_idx: int, p_primary: float) -> np.ndarray:
    """Build a length-K probability vector with mass p_primary on primary_idx
    and the remaining (1 - p_primary) distributed uniformly over the others."""
    if k == 1 or p_primary >= 1.0:
        vec = np.zeros(k, dtype=np.float32)
        vec[primary_idx] = 1.0
        return vec
    remainder = (1.0 - p_primary) / (k - 1)
    vec = np.full(k, remainder, dtype=np.float32)
    vec[primary_idx] = p_primary
    return vec


def _pairwise_similarity(p: np.ndarray, kind: str) -> np.ndarray:
    """Pairwise similarity between rows of a probability matrix."""
    if kind == "inner_product":
        return p @ p.T
    if kind == "cosine":
        norms = np.linalg.norm(p, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        normed = p / norms
        return normed @ normed.T
    if kind == "bhattacharyya":
        return np.sqrt(np.clip(p, 0, 1)) @ np.sqrt(np.clip(p, 0, 1)).T
    raise ValueError(f"Unknown similarity kind: {kind}")


def _cut(z: np.ndarray, k: int) -> np.ndarray:
    """Cut a scipy dendrogram at exactly K clusters (1-indexed labels from
    fcluster; we keep that convention)."""
    return fcluster(z, t=k, criterion="maxclust")


def _silhouette_at_k(z: np.ndarray, a: np.ndarray, k: int) -> float:
    """Silhouette of the partition cut from Z at K, computed on D = 1 - A."""
    if k < 2 or k > a.shape[0] - 1:
        return -1.0
    labels = _cut(z, k)
    if len(np.unique(labels)) < 2:
        return -1.0
    d = 1.0 - a
    np.fill_diagonal(d, 0.0)
    d = (d + d.T) / 2.0
    return float(silhouette_score(d, labels, metric="precomputed"))


def _mean_off_diagonal(m: np.ndarray) -> float:
    """Mean of off-diagonal entries (used for logging AMI summary)."""
    n = m.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(m[mask].mean())


# =============================================================================
# Save outputs
# =============================================================================


def save_outputs(result: ConsensusResult, out_dir: Path) -> None:
    """Persist the full ConsensusResult to disk.

    Layout (everything under out_dir):
      pairwise_ami.csv
      boundary_papers.csv
      consensus_summary.json
      hard/dendrogram.json
      hard/partition_auto.csv
      hard/partition_k{K}.csv   (one per demonstration K)
      hard/co_association.parquet      (if save_full_matrices)
      soft/  …same layout if soft enabled
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pairwise AMI
    if result.pairwise_ami is not None:
        result.pairwise_ami.to_csv(out_dir / "pairwise_ami.csv")

    # Boundary papers
    if result.boundary_df is not None:
        result.boundary_df.to_csv(out_dir / "boundary_papers.csv", index=False)

    # Per-variant
    if result.hard_co_association is not None:
        _save_variant(out_dir / "hard", "hard", result)
    if result.soft_co_association is not None:
        _save_variant(out_dir / "soft", "soft", result)

    # Summary
    summary = _build_summary(result)
    (out_dir / "consensus_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    logger.info("Consensus outputs written to %s", out_dir)


def _save_variant(out_dir: Path, variant: str, result: ConsensusResult) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    z = getattr(result, f"{variant}_dendrogram_z")
    partition_auto = getattr(result, f"{variant}_partition_auto")
    partitions_demo: dict[int, np.ndarray] = getattr(result, f"{variant}_partitions_demo")
    a = getattr(result, f"{variant}_co_association")

    # Dendrogram → JSON (scipy linkage matrix, plus the uids for re-association)
    (out_dir / "dendrogram.json").write_text(json.dumps({
        "linkage_z": z.tolist() if z is not None else None,
        "paper_uids": result.paper_uids,
    }))

    # Partition at auto-K
    if partition_auto is not None:
        pd.DataFrame({
            "uid": result.paper_uids,
            "consensus_cluster": partition_auto,
        }).to_csv(out_dir / "partition_auto.csv", index=False)

    # Demonstration cuts
    for k, partition in partitions_demo.items():
        pd.DataFrame({
            "uid": result.paper_uids,
            "consensus_cluster": partition,
        }).to_csv(out_dir / f"partition_k{k}.csv", index=False)

    # Full matrix (optional — large)
    if a is not None and result.settings is not None and result.settings.output.save_full_matrices:
        np.save(out_dir / "co_association.npy", a)


def _build_summary(result: ConsensusResult) -> dict:
    """Headline numbers for the methodology paper."""
    summary: dict = {
        "n_papers": len(result.paper_uids),
        "methods": result.methods,
    }
    if result.pairwise_ami is not None:
        ami = result.pairwise_ami.to_numpy()
        summary["pairwise_ami"] = {
            "mean_off_diagonal": _mean_off_diagonal(ami),
            "min_off_diagonal": float(ami[~np.eye(ami.shape[0], dtype=bool)].min()),
            "max_off_diagonal": float(ami[~np.eye(ami.shape[0], dtype=bool)].max()),
        }
    if result.hard_co_association is not None:
        summary["hard"] = {
            "k_auto": result.hard_k_auto,
            "silhouette_score": result.hard_silhouette_score,
            "mean_co_association": float(np.mean(result.hard_co_association)),
        }
    if result.soft_co_association is not None:
        summary["soft"] = {
            "k_auto": result.soft_k_auto,
            "silhouette_score": result.soft_silhouette_score,
            "mean_co_association": float(np.mean(result.soft_co_association)),
        }
    if result.boundary_df is not None:
        n_boundary = int(result.boundary_df["is_boundary"].sum())
        summary["boundary"] = {
            "n_boundary": n_boundary,
            "fraction_boundary": n_boundary / len(result.boundary_df),
            "agreement_threshold": result.settings.boundary.agreement_threshold if result.settings else None,
        }
    return summary
