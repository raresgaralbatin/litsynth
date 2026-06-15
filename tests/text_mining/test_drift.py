"""Tests for src/text_mining/drift.py.

Builds a synthetic mini-corpus with ~20 papers spread across 3 decades.
The Word2Vec approach is verified end-to-end on the synthetic corpus;
the LLM approach is tested in mock mode (no API key required).
SPECTER embeddings are stubbed with deterministic random vectors so
Approach A's centroid trajectory has a known shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.text_mining.drift import (
    DriftAnalyzer,
    DriftResult,
    DriftSettings,
    save_outputs,
)


# ---------------------------------------------------------------------------
# Fixture: tiny synthetic run + processed_dir
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_run(tmp_path: Path) -> tuple[Path, Path, str]:
    """Build a minimal data/outputs/{run_id}/ + data/processed/ pair.

    Returns: (run_dir, processed_dir, run_id).

    21 papers across 1990s/2000s/2010s, with synthetic abstracts that mention
    "flow" plus decade-specific neighbor words so the Word2Vec drift signal
    has something to find:
        1990s → "flow" co-occurs with "creativity", "art", "intrinsic"
        2000s → "flow" co-occurs with "online", "game", "engagement"
        2010s → "flow" co-occurs with "tourism", "destination", "wellbeing"
    """
    run_id = "test_drift"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    run_dir = tmp_path / "outputs" / run_id
    (run_dir / "bertopic").mkdir(parents=True)

    decade_vocabs = {
        1990: ["creativity", "art", "intrinsic", "motivation", "self"],
        2000: ["online", "game", "engagement", "user", "experience"],
        2010: ["tourism", "destination", "wellbeing", "visitor", "satisfaction"],
    }

    rng = np.random.default_rng(0)
    papers_rows = []
    tokenized_docs = {}
    uids: list[str] = []
    years: list[int] = []

    paper_idx = 0
    for decade_start, vocab in decade_vocabs.items():
        for k in range(7):  # 7 papers per decade × 3 decades = 21 papers
            year = decade_start + (k % 9)
            uid = f"doi:test/{paper_idx:03d}"
            uids.append(uid)
            years.append(year)
            # Tokens: a chunk of "flow" + decade vocab repeated for W2V training
            tokens = (["flow"] * 8 + vocab * 4 + ["paper", "study", "result"] * 3)
            rng.shuffle(tokens)
            tokenized_docs[uid] = tokens
            abstract = (
                f"This study explores {decade_vocabs[decade_start][0]} and flow "
                f"in {year}. " + " ".join(vocab) + " " + " ".join(vocab[:2]) + " flow."
            )
            papers_rows.append({
                "uid": uid,
                "title": f"Paper {paper_idx}",
                "abstract": abstract,
                "year": year,
                "authors": ["Test, A."],
                "keywords_author": [],
                "keywords_index": [],
                "doi": None,
                "references": [],
                "citation_count": None,
                "research_areas": [],
                "source_db": "test",
                "raw": "{}",  # JSON string — matches ProcessedCorpus._save_papers
            })
            paper_idx += 1

    # Write per-paper tables
    pd.DataFrame(papers_rows).to_parquet(processed_dir / f"papers_{run_id}.parquet")
    (processed_dir / f"tokenized_{run_id}.json").write_text(json.dumps(tokenized_docs))

    # Stub SPECTER embeddings: distinct cluster per decade so centroid drift
    # is non-trivial. 768 dims, decade-specific offset.
    n = len(uids)
    embeddings = rng.standard_normal((n, 768)).astype(np.float32) * 0.1
    for i, year in enumerate(years):
        decade = (year // 10) * 10
        offset_idx = {1990: 0, 2000: 10, 2010: 20}[decade]
        embeddings[i, offset_idx:offset_idx + 5] += 1.0
    np.save(processed_dir / "embeddings_specter.npy", embeddings)
    (processed_dir / "embeddings_specter.meta.json").write_text(json.dumps({
        "n_docs": n, "uid_hash": "stub", "model_name": "stub", "embedding_dim": 768,
    }))

    # Stub BERTopic outputs: every paper assigned to topic 0; topic 0's top
    # words contain "flow" so the bertopic_topic_membership filter passes them.
    pd.DataFrame({
        "uid": uids,
        "topic_id": [0] * n,
        "topic_label_auto": ["t0"] * n,
        "topic_label_llm": [None] * n,
        "topic_probability": [0.8] * n,
        "is_outlier": [False] * n,
        "year": years,
    }).to_parquet(run_dir / "bertopic" / "doc_topics.parquet")

    (run_dir / "bertopic" / "topic_keywords.json").write_text(json.dumps({
        "0": {
            "label_auto": "0_flow",
            "keywords": ["flow", "experience", "study", "engagement"],
            "label_llm": None,
        },
    }))

    # Stub meta.json that ProcessedCorpus.load needs (cache-integrity check)
    (processed_dir / f"meta_{run_id}.json").write_text(json.dumps({
        "run_id": run_id,
        "vocab": list({t for doc in tokenized_docs.values() for t in doc}),
        "paper_count": n,
        "token_count": sum(len(t) for t in tokenized_docs.values()),
        "created_at": "2026-06-15T00:00:00",
        "config_path": "test",
        "input_path": "test",
    }))

    return run_dir, processed_dir, run_id


@pytest.fixture
def small_settings() -> DriftSettings:
    """Settings tuned for the 21-paper synthetic corpus."""
    return DriftSettings.model_validate({
        "seed_concept": "flow",
        "related_concepts": ["flow_experience"],
        "bins": {
            "type": "decade",
            "start_year": 1990,
            "end_year": 2020,
        },
        "flow_relevance": {
            "strategy": "bertopic_topic_membership",
            "keyword_match": ["flow"],
            "top_n_words": 10,
        },
        "approach_a": {
            "enabled": True,
            "min_papers_per_bin": 2,
        },
        "approach_b": {
            "enabled": True,
            "min_docs_per_bin": 5,
            "word2vec": {
                "vector_size": 50,
                "window": 3,
                "min_count": 2,
                "workers": 1,
                "epochs": 10,
                "sg": 1,
            },
            "neighbor_count": 5,
            "compute_overlap_matrix": True,
        },
        "approach_c": {
            "enabled": True,
            "mock": True,
            "max_abstracts_per_call": 10,
        },
    })


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestDriftSettings:
    def test_defaults_apply(self) -> None:
        s = DriftSettings()
        assert s.seed_concept == "flow"
        assert s.bins.type == "decade"
        assert s.approach_a.enabled is True
        assert s.approach_b.enabled is True
        assert s.approach_c.enabled is True
        assert s.approach_c.mock is False

    def test_extra_field_rejected(self) -> None:
        with pytest.raises(Exception):
            DriftSettings.model_validate({"unknown_param": True})


# ---------------------------------------------------------------------------
# Bin computation
# ---------------------------------------------------------------------------


class TestBinComputation:
    def test_decade_bins_labelled_correctly(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        run_dir, processed_dir, run_id = synthetic_run
        analyzer = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id)
        labels, edges = analyzer._compute_bins()
        assert labels == ["1990s", "2000s", "2010s"]
        assert edges == [1990, 2000, 2010, 2020]


# ---------------------------------------------------------------------------
# Approach A — SPECTER centroid trajectory
# ---------------------------------------------------------------------------


class TestApproachA:
    def test_centroid_matrix_shape(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        # Disable B and C to isolate A
        small_settings.approach_b.enabled = False
        small_settings.approach_c.enabled = False
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        assert result.centroid_cosine_matrix is not None
        assert result.centroid_cosine_matrix.shape == (3, 3)
        # Symmetry
        m = result.centroid_cosine_matrix.to_numpy()
        assert np.allclose(m, m.T)
        # Diagonal = 1.0
        assert np.allclose(np.diag(m), 1.0, atol=1e-5)

    def test_drift_from_first_decreases_over_time(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        """Synthetic decade-specific embedding offsets mean later bins drift
        further from the first."""
        small_settings.approach_b.enabled = False
        small_settings.approach_c.enabled = False
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        cosines = result.centroid_drift_from_first.to_numpy()
        # First entry is self-cosine = 1.0; later bins should be < 1.0
        assert cosines[0] == pytest.approx(1.0, abs=1e-5)
        assert cosines[1] < cosines[0]
        assert cosines[2] < cosines[0]


# ---------------------------------------------------------------------------
# Approach B — diachronic Word2Vec
# ---------------------------------------------------------------------------


class TestApproachB:
    def test_per_bin_neighbors_contain_decade_vocab(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        """1990s neighbors of 'flow' should include 'creativity' or 'art';
        2010s should include 'tourism' or 'destination'."""
        small_settings.approach_a.enabled = False
        small_settings.approach_c.enabled = False
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()

        nbrs_1990 = {w for w, _ in result.per_bin_neighbors.get("1990s", [])}
        nbrs_2010 = {w for w, _ in result.per_bin_neighbors.get("2010s", [])}
        assert nbrs_1990 & {"creativity", "art", "intrinsic", "motivation", "self"}
        assert nbrs_2010 & {"tourism", "destination", "wellbeing", "visitor", "satisfaction"}

    def test_jaccard_diagonal_is_one(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        small_settings.approach_a.enabled = False
        small_settings.approach_c.enabled = False
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        m = result.neighborhood_jaccard_matrix.to_numpy()
        assert np.allclose(np.diag(m), 1.0)

    def test_jaccard_decreases_between_distant_decades(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        """1990s and 2010s use disjoint decade vocabs, so their neighbor sets
        should have lower Jaccard than identical-decade comparisons."""
        small_settings.approach_a.enabled = False
        small_settings.approach_c.enabled = False
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        m = result.neighborhood_jaccard_matrix
        assert m.loc["1990s", "2010s"] < 1.0


# ---------------------------------------------------------------------------
# Approach C — LLM (mock)
# ---------------------------------------------------------------------------


class TestApproachC:
    def test_mock_summaries_produced_for_each_bin(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        small_settings.approach_a.enabled = False
        small_settings.approach_b.enabled = False
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        assert result.llm_was_mock is True
        assert set(result.per_bin_llm_summaries.keys()) == {"1990s", "2000s", "2010s"}
        for summary in result.per_bin_llm_summaries.values():
            assert "MOCK SUMMARY" in summary


# ---------------------------------------------------------------------------
# Full pipeline + save outputs
# ---------------------------------------------------------------------------


class TestFullPipelineAndSave:
    def test_all_three_approaches_run(
        self, synthetic_run: tuple[Path, Path, str], small_settings: DriftSettings
    ) -> None:
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        assert result.centroid_cosine_matrix is not None
        assert result.per_bin_neighbors
        assert result.per_bin_llm_summaries

    def test_save_outputs_writes_expected_files(
        self,
        synthetic_run: tuple[Path, Path, str],
        small_settings: DriftSettings,
        tmp_path: Path,
    ) -> None:
        run_dir, processed_dir, run_id = synthetic_run
        result = DriftAnalyzer(small_settings, run_dir, processed_dir, run_id).analyze()
        out = tmp_path / "drift_out"
        save_outputs(result, out)
        assert (out / "bin_counts.csv").exists()
        assert (out / "drift_summary.json").exists()
        assert (out / "approach_a" / "centroid_cosine.csv").exists()
        assert (out / "approach_b" / "per_bin_neighbors.csv").exists()
        assert (out / "approach_c" / "per_bin_summaries.md").exists()
