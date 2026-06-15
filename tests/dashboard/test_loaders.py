"""Tests for src/dashboard/utils/loaders.py.

Each loader is exercised against a tiny synthetic on-disk fixture.
Loaders raise FileNotFoundError when artefacts are absent — the dashboard
relies on this to surface 'this track has not been run yet' empty states,
so we verify the exception type explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dashboard.utils import loaders


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """A run dir with one of each artefact type for loader exercise."""
    rd = tmp_path / "outputs" / "run1"

    # papers / all_methods
    rd.mkdir(parents=True)
    pd.DataFrame([
        {"uid": "doi:x/1", "title": "T1", "authors": "A", "year": 2020, "doi": "x/1"},
        {"uid": "doi:x/2", "title": "T2", "authors": "B", "year": 2021, "doi": "x/2"},
    ]).to_csv(rd / "all_methods_papers.csv", index=False)

    # BERTopic
    (rd / "bertopic").mkdir()
    pd.DataFrame({
        "Topic": [-1, 0, 1], "Count": [5, 100, 80], "Name": ["-1_x", "0_y", "1_z"],
        "Representation": ["", "", ""], "Representative_Docs": ["", "", ""],
    }).to_csv(rd / "bertopic" / "topic_info.csv", index=False)
    (rd / "bertopic" / "topic_keywords.json").write_text(json.dumps({
        "-1": {"keywords": ["a", "b"], "label_auto": "out", "label_llm": None},
        "0": {"keywords": ["flow", "experience"], "label_auto": "0_flow", "label_llm": None},
        "1": {"keywords": ["game", "vr"], "label_auto": "1_game", "label_llm": None},
    }))
    pd.DataFrame({
        "uid": ["doi:x/1", "doi:x/2"], "topic_id": [0, 1],
        "topic_probability": [0.8, 0.7], "is_outlier": [False, False],
    }).to_parquet(rd / "bertopic" / "doc_topics.parquet")

    # Classical
    (rd / "classical").mkdir()
    (rd / "classical" / "nmf_topic_words.json").write_text(json.dumps({
        "0": ["flow", "engagement"], "1": ["materialism", "consumer"],
    }))
    pd.DataFrame({
        "uid": ["doi:x/1", "doi:x/2"], "topic_id": [0, 1],
        "topic_prob": [0.6, 0.7], "topic_label": ["flow", "mat"], "year": [2020, 2021],
    }).to_parquet(rd / "classical" / "nmf_doc_topics.parquet")

    # Cooccurrence
    (rd / "cooccurrence").mkdir()
    (rd / "cooccurrence" / "community_summary.json").write_text(json.dumps([
        {"id": 0, "name": "flow", "size": 12, "top_concepts": ["flow", "experience"]},
    ]))
    pd.DataFrame({
        "uid": ["doi:x/1"], "title": ["T1"], "authors": ["A"], "year": [2020],
        "primary_community": ["flow"], "primary_community_id": [0.0],
        "n_concepts_in_primary": [3], "total_concepts_matched": [5],
    }).to_csv(rd / "cooccurrence" / "papers.csv", index=False)

    # Consensus
    (rd / "consensus").mkdir()
    (rd / "consensus" / "consensus_summary.json").write_text(json.dumps({
        "n_papers": 2, "methods": ["cooccurrence", "bertopic", "nmf", "lda"],
        "pairwise_ami": {"mean_off_diagonal": 0.18},
        "hard": {"k_auto": 2}, "soft": {"k_auto": 2},
        "boundary": {"n_boundary": 0, "fraction_boundary": 0.0},
    }))
    pd.DataFrame(
        [[1.0, 0.5], [0.5, 1.0]],
        index=["bertopic", "nmf"], columns=["bertopic", "nmf"],
    ).to_csv(rd / "consensus" / "pairwise_ami.csv")
    pd.DataFrame({
        "uid": ["doi:x/1", "doi:x/2"], "consensus_cluster": [1, 1],
        "agreement_score": [1.0, 0.4], "is_boundary": [False, True],
    }).to_csv(rd / "consensus" / "boundary_papers.csv", index=False)
    (rd / "consensus" / "hard").mkdir()
    np.save(rd / "consensus" / "hard" / "co_association.npy", np.eye(2, dtype=np.float32))
    (rd / "consensus" / "hard" / "dendrogram.json").write_text(json.dumps({
        "linkage_z": [[0, 1, 0.5, 2]],
        "paper_uids": ["doi:x/1", "doi:x/2"],
    }))

    # Drift
    (rd / "drift").mkdir()
    (rd / "drift" / "drift_summary.json").write_text(json.dumps({
        "seed_concept": "flow",
        "bin_labels": ["1990s", "2000s"],
        "approach_a": {"max_drift_from_first": 0.05, "drifted_bin": "2000s"},
    }))
    (rd / "drift" / "approach_a").mkdir()
    pd.DataFrame(
        [[1.0, 0.95], [0.95, 1.0]],
        index=["1990s", "2000s"], columns=["1990s", "2000s"],
    ).to_csv(rd / "drift" / "approach_a" / "centroid_cosine.csv")
    (rd / "drift" / "approach_b").mkdir()
    pd.DataFrame({
        "bin": ["1990s"], "neighbor": ["creativity"], "similarity": [0.85], "rank": [0],
    }).to_csv(rd / "drift" / "approach_b" / "per_bin_neighbors.csv", index=False)
    pd.DataFrame(
        [[1.0, 0.2], [0.2, 1.0]],
        index=["1990s", "2000s"], columns=["1990s", "2000s"],
    ).to_csv(rd / "drift" / "approach_b" / "neighborhood_jaccard.csv")
    (rd / "drift" / "approach_c").mkdir()
    (rd / "drift" / "approach_c" / "per_bin_summaries.md").write_text(
        "# Drift summaries\n\n## 1990s\nflow as creativity construct.\n"
    )

    return rd


# ---- production tracks -------------------------------------------------------


class TestProductionLoaders:
    def test_all_methods_table(self, run_dir: Path) -> None:
        df = loaders.load_all_methods_table(run_dir)
        assert len(df) == 2

    def test_bertopic_topic_info_drops_representative_docs(
        self, run_dir: Path
    ) -> None:
        df = loaders.load_bertopic_topic_info(run_dir)
        assert "Representative_Docs" not in df.columns
        assert len(df) == 3

    def test_bertopic_topic_keywords(self, run_dir: Path) -> None:
        kw = loaders.load_bertopic_topic_keywords(run_dir)
        assert kw["0"]["keywords"][0] == "flow"

    def test_classical_topic_words(self, run_dir: Path) -> None:
        words = loaders.load_classical_topic_words(run_dir, "nmf")
        assert "0" in words
        assert words["0"][0] == "flow"

    def test_cooccurrence_summary(self, run_dir: Path) -> None:
        summary = loaders.load_cooccurrence_summary(run_dir)
        assert summary[0]["name"] == "flow"


# ---- innovation tracks ------------------------------------------------------


class TestInnovationLoaders:
    def test_consensus_summary(self, run_dir: Path) -> None:
        s = loaders.load_consensus_summary(run_dir)
        assert s["pairwise_ami"]["mean_off_diagonal"] == pytest.approx(0.18)

    def test_consensus_pairwise_ami(self, run_dir: Path) -> None:
        ami = loaders.load_consensus_pairwise_ami(run_dir)
        assert list(ami.columns) == ["bertopic", "nmf"]

    def test_consensus_boundary_papers(self, run_dir: Path) -> None:
        bp = loaders.load_consensus_boundary_papers(run_dir)
        assert bp["is_boundary"].sum() == 1

    def test_consensus_co_association(self, run_dir: Path) -> None:
        m = loaders.load_consensus_co_association(run_dir, "hard")
        assert m is not None
        assert m.shape == (2, 2)

    def test_drift_summary(self, run_dir: Path) -> None:
        s = loaders.load_drift_summary(run_dir)
        assert s["seed_concept"] == "flow"

    def test_drift_centroid_cosine(self, run_dir: Path) -> None:
        m = loaders.load_drift_centroid_cosine(run_dir)
        assert m is not None
        assert m.shape == (2, 2)

    def test_drift_neighbors(self, run_dir: Path) -> None:
        n = loaders.load_drift_neighbors(run_dir)
        assert n is not None
        assert n["neighbor"].iloc[0] == "creativity"

    def test_drift_llm_summaries_returns_markdown(self, run_dir: Path) -> None:
        md = loaders.load_drift_llm_summaries(run_dir)
        assert md is not None
        assert "Drift summaries" in md


# ---- empty-state behaviour ---------------------------------------------------


class TestMissingArtefacts:
    def test_bertopic_keywords_raises_on_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            loaders.load_bertopic_topic_keywords(tmp_path)

    def test_classical_words_raises_on_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            loaders.load_classical_topic_words(tmp_path, "nmf")

    def test_consensus_co_association_returns_none_on_missing(
        self, tmp_path: Path
    ) -> None:
        # Optional artefact: returns None rather than raising.
        assert loaders.load_consensus_co_association(tmp_path) is None

    def test_drift_neighbors_returns_none_on_missing(self, tmp_path: Path) -> None:
        assert loaders.load_drift_neighbors(tmp_path) is None
