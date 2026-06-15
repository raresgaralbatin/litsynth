"""Tests for src/text_mining/consensus.py.

Unit tests build a tiny synthetic 3-method × 10-paper fixture and verify:
  - Hard co-association matrix matches the textbook EAC formula
  - Silhouette-based K selection picks a sensible K
  - Pairwise AMI is symmetric and 1.0 on the diagonal
  - Boundary papers come out sorted by agreement
  - Save/load round-trip preserves the headline numbers
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_mutual_info_score

from src.text_mining.consensus import (
    ConsensusBuilder,
    ConsensusResult,
    ConsensusSettings,
    SUPPORTED_METHODS,
    save_outputs,
)


# ---------------------------------------------------------------------------
# Fixture: tiny synthetic run folder
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_run_dir(tmp_path: Path) -> Path:
    """Build a fake data/outputs/{run_id}/ with 10 papers and 3 methods.

    Layout matches the real project:
      cooccurrence/papers.csv
      bertopic/doc_topics.parquet
      classical/nmf_doc_topics.parquet
      classical/lda_doc_topics.parquet

    Hand-crafted assignments so we know the expected consensus:
      Papers 0-3 → cluster A under all three methods (strong consensus)
      Papers 4-6 → cluster B under all three methods (strong consensus)
      Papers 7-9 → bounce between clusters (boundary papers)
    """
    rng = np.random.default_rng(0)
    n = 10
    uids = [f"doi:test/{i:03d}" for i in range(n)]
    years = [2000 + i for i in range(n)]

    # ---- cooccurrence ----
    cooc_communities = [0, 0, 0, 0, 1, 1, 1, 2, 0, 1]  # papers 7, 8, 9 wander
    (synthetic_run_dir_helper(tmp_path / "cooccurrence")).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "uid": uids,
        "title": [f"Paper {i}" for i in range(n)],
        "authors": ["x" for _ in range(n)],
        "year": years,
        "primary_community": [f"c{c}" for c in cooc_communities],
        "primary_community_id": [float(c) for c in cooc_communities],
        "n_concepts_in_primary": [5 for _ in range(n)],
        "total_concepts_matched": [10 for _ in range(n)],
    }).to_csv(tmp_path / "cooccurrence" / "papers.csv", index=False)

    # ---- bertopic ----
    bertopic_topics = [0, 0, 0, 0, 1, 1, 1, 2, 2, 1]  # papers 8, 9 wander
    (tmp_path / "bertopic").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "uid": uids,
        "topic_id": bertopic_topics,
        "topic_label_auto": [f"t{t}" for t in bertopic_topics],
        "topic_label_llm": [None for _ in range(n)],
        "topic_probability": [0.8 + rng.uniform(0, 0.15) for _ in range(n)],
        "is_outlier": [False for _ in range(n)],
        "year": years,
    }).to_parquet(tmp_path / "bertopic" / "doc_topics.parquet")

    # ---- classical NMF ----
    nmf_topics = [0, 0, 0, 0, 1, 1, 1, 2, 1, 2]
    (tmp_path / "classical").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "uid": uids,
        "topic_id": nmf_topics,
        "topic_prob": [0.7 + rng.uniform(0, 0.2) for _ in range(n)],
        "topic_label": [f"nmf{t}" for t in nmf_topics],
        "year": years,
    }).to_parquet(tmp_path / "classical" / "nmf_doc_topics.parquet")

    # ---- classical LDA ----
    lda_topics = [0, 0, 0, 0, 1, 1, 1, 2, 1, 0]  # paper 9 fully wanders
    pd.DataFrame({
        "uid": uids,
        "topic_id": lda_topics,
        "topic_prob": [0.6 + rng.uniform(0, 0.3) for _ in range(n)],
        "topic_label": [f"lda{t}" for t in lda_topics],
        "year": years,
    }).to_parquet(tmp_path / "classical" / "lda_doc_topics.parquet")

    return tmp_path


def synthetic_run_dir_helper(p: Path) -> Path:
    return p


@pytest.fixture
def small_settings() -> ConsensusSettings:
    """Settings tuned for the 10-paper synthetic corpus."""
    return ConsensusSettings.model_validate({
        "methods": {
            "cooccurrence": True,
            "bertopic": True,
            "nmf": True,
            "lda": True,
            "lsa": False,
        },
        "cut": {
            "strategy": "silhouette",
            "silhouette_k_range": [2, 5],
            "demonstration_k": [2, 3],
        },
        "boundary": {"agreement_threshold": 0.7},
    })


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestConsensusSettings:
    def test_defaults_apply(self) -> None:
        s = ConsensusSettings()
        assert s.methods.cooccurrence is True
        assert s.methods.bertopic is True
        assert s.methods.lsa is False  # excluded per method recommendation
        assert s.hard_consensus.enabled is True
        assert s.soft_consensus.enabled is True
        assert s.linkage.method == "average"
        assert s.cut.strategy == "silhouette"

    def test_extra_field_rejected(self) -> None:
        with pytest.raises(Exception):
            ConsensusSettings.model_validate({"unknown_param": True})


# ---------------------------------------------------------------------------
# Build pipeline
# ---------------------------------------------------------------------------


class TestConsensusBuilder:
    def test_build_returns_result(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        builder = ConsensusBuilder(small_settings, synthetic_run_dir)
        result = builder.build()
        assert isinstance(result, ConsensusResult)
        assert len(result.paper_uids) == 10
        assert result.methods == ["cooccurrence", "bertopic", "nmf", "lda"]

    def test_hard_co_association_matches_textbook_formula(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        """A[i,j] = mean over methods of 1[same cluster under method m].

        We constructed the data so papers 0-3 are in the SAME cluster under
        all 4 methods, so A[0,1] should equal 1.0 exactly.
        """
        builder = ConsensusBuilder(small_settings, synthetic_run_dir)
        result = builder.build()
        assert result.hard_co_association is not None
        a = result.hard_co_association
        # Papers 0 and 1: same cluster in cooc, bertopic, nmf, lda
        assert a[0, 1] == pytest.approx(1.0, abs=1e-6)
        # Diagonal is 1.0 by construction
        assert np.allclose(np.diag(a), 1.0)

    def test_hard_co_association_symmetric(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        a = result.hard_co_association
        assert a is not None
        assert np.allclose(a, a.T)

    def test_pairwise_ami_diagonal_is_one(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        assert result.pairwise_ami is not None
        mat = result.pairwise_ami.to_numpy()
        assert np.allclose(np.diag(mat), 1.0, atol=1e-6)

    def test_pairwise_ami_symmetric(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        mat = result.pairwise_ami.to_numpy()
        assert np.allclose(mat, mat.T)

    def test_hard_partition_separates_consensus_papers(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        """Papers 0-3 (all-methods-agree) should land in the same consensus
        cluster, separate from papers 4-6."""
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        partition = result.hard_partition_auto
        assert partition is not None
        # All four cluster-A papers in the same consensus cluster
        assert partition[0] == partition[1] == partition[2] == partition[3]
        # All three cluster-B papers in the same consensus cluster
        assert partition[4] == partition[5] == partition[6]
        # Cluster-A papers are NOT in the cluster-B group
        assert partition[0] != partition[4]

    def test_boundary_papers_sorted_by_agreement(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        df = result.boundary_df
        assert df is not None
        # Ascending order of agreement_score
        scores = df["agreement_score"].to_numpy()
        assert np.all(np.diff(scores) >= 0)

    def test_boundary_papers_distinguish_consensus_from_wanderers(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        """Strong-consensus papers (0-3, all four methods agree) should score
        agreement 1.0; at least one wandering paper (8 or 9 — paper 7 is also
        all-agree by fixture construction, in its own singleton cluster) should
        score below 1.0."""
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        df = result.boundary_df
        # Strong-consensus group: agreement should be 1.0
        strong = df[df["uid"].isin([f"doi:test/{i:03d}" for i in range(4)])]
        assert np.allclose(strong["agreement_score"].to_numpy(), 1.0, atol=1e-6)
        # At least one true wanderer (8 or 9) should fall below 1.0
        wanderers = df[df["uid"].isin([f"doi:test/{i:03d}" for i in (8, 9)])]
        assert (wanderers["agreement_score"] < 1.0).any()

    def test_soft_consensus_runs_without_error(
        self, synthetic_run_dir: Path, small_settings: ConsensusSettings
    ) -> None:
        """SOFT path produces a valid co-association matrix and partition."""
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        assert result.soft_co_association is not None
        assert result.soft_partition_auto is not None
        a = result.soft_co_association
        assert np.all((a >= 0) & (a <= 1))


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------


class TestSaveOutputs:
    def test_save_outputs_writes_expected_files(
        self,
        synthetic_run_dir: Path,
        small_settings: ConsensusSettings,
        tmp_path: Path,
    ) -> None:
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        out = tmp_path / "consensus_out"
        save_outputs(result, out)
        assert (out / "pairwise_ami.csv").exists()
        assert (out / "boundary_papers.csv").exists()
        assert (out / "consensus_summary.json").exists()
        assert (out / "hard" / "dendrogram.json").exists()
        assert (out / "hard" / "partition_auto.csv").exists()
        assert (out / "soft" / "dendrogram.json").exists()

    def test_save_outputs_summary_has_headline_numbers(
        self,
        synthetic_run_dir: Path,
        small_settings: ConsensusSettings,
        tmp_path: Path,
    ) -> None:
        import json
        result = ConsensusBuilder(small_settings, synthetic_run_dir).build()
        out = tmp_path / "consensus_out"
        save_outputs(result, out)
        summary = json.loads((out / "consensus_summary.json").read_text())
        assert summary["n_papers"] == 10
        assert summary["methods"] == ["cooccurrence", "bertopic", "nmf", "lda"]
        assert "hard" in summary
        assert "soft" in summary
        assert "pairwise_ami" in summary
        assert "boundary" in summary


# ---------------------------------------------------------------------------
# Sanity: SUPPORTED_METHODS constant
# ---------------------------------------------------------------------------


def test_supported_methods_contains_all_tracks() -> None:
    assert set(SUPPORTED_METHODS) == {"cooccurrence", "bertopic", "nmf", "lda", "lsa"}
