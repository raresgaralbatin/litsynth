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

    # Consensus + drift fixtures removed 2026-06-20 along with the tracks.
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


# Innovation-track tests (consensus + drift) removed 2026-06-20.
# Empty-state coverage is now limited to production tracks.


# ---- empty-state behaviour ---------------------------------------------------


class TestMissingArtefacts:
    def test_bertopic_keywords_raises_on_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            loaders.load_bertopic_topic_keywords(tmp_path)

    def test_classical_words_raises_on_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            loaders.load_classical_topic_words(tmp_path, "nmf")
