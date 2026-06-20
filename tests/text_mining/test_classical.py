"""Tests for Track C — classical topic modeling (LSA + LDA + NMF).

Tests are designed to run quickly on a small synthetic corpus (the same
sample_corpus fixture used in Phase 2 tests). A cc_config_fast fixture
provides a narrow grid search (n_topics 3–5, n_seeds=1) so tests complete
in seconds without the full grid search penalty.

Test coverage:
  TF-IDF:     vocabulary subset, matrix shape, uid order
  LSA:        top words per topic, doc-topic shape, explained variance
  LDA:        coherence grid, row-sum probability, n_topics in range, top words, df structure
  NMF:        reconstruction finite, non-negativity, n_topics in range
  Metrics:    topic diversity in [0,1], IRBO in [0,1], multi_metric_table structure
  Comparison: all methods present (3 and 4 models), Jaccard shape and range,
              IRBO matrix shape and range, agreement summary nonempty
  Persistence: outputs written, parquet roundtrip
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.text_mining.classical import (
    ClassicalTopicModel,
    ClassicalResult,
    save_classical_outputs,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cc_config_fast() -> dict:
    """Fast config for tests: small grid, 1 seed, few iterations."""
    return {
        "tfidf": {
            "max_df": 1.0,   # no filtering — corpus is too small
            "min_df": 1,
            "max_features": 500,
            "ngram_range": [1, 1],
            "sublinear_tf": True,
        },
        "lsa": {
            "n_topics_min": 3,
            "n_topics_max": 5,
            "n_topics_step": 1,
            "n_iter": 5,
            "algorithm": "randomized",
        },
        "lda": {
            "n_topics_min": 3,
            "n_topics_max": 5,
            "n_topics_step": 1,
            "max_iter": 20,
            "learning_method": "online",
            "learning_offset": 10.0,
            "doc_topic_prior": None,
            "topic_word_prior": None,
            "n_jobs": 1,
        },
        "nmf": {
            "n_topics_min": 3,
            "n_topics_max": 5,
            "n_topics_step": 1,
            "max_iter": 50,
            "init": "random",   # nndsvda fails on very small matrices
            "solver": "cd",
            "l1_ratio": 0.0,
            "alpha_W": 0.0,
            "alpha_H": 0.0,
            "tol": 0.001,
        },
        "coherence": {
            "metric": "c_v",
            "extra_metrics": ["c_umass", "c_npmi"],
            "topn": 5,
            "processes": 1,
        },
        "comparison": {
            "n_seeds": 1,
            "jaccard_threshold": 0.20,
            "irbo_p": 0.9,
        },
    }


@pytest.fixture
def cc_model(cc_config_fast, tmp_settings) -> ClassicalTopicModel:
    """Instantiated ClassicalTopicModel with fast config."""
    return ClassicalTopicModel(cc_config_fast, tmp_settings)


@pytest.fixture
def tmp_settings(tmp_path) -> object:
    """Minimal settings object exposing .seed."""
    class _Settings:
        seed = 42
    return _Settings()


@pytest.fixture
def tfidf_result(cc_model, sample_corpus):
    """Pre-built TFIDFResult on the synthetic corpus."""
    return cc_model.build_tfidf(sample_corpus)


@pytest.fixture
def lda_result(cc_model, tfidf_result, sample_corpus):
    """Pre-fit LDA ClassicalResult."""
    return cc_model.fit_lda(tfidf_result, sample_corpus)


@pytest.fixture
def lsa_result(cc_model, tfidf_result, sample_corpus):
    """Pre-fit LSA ClassicalResult."""
    return cc_model.fit_lsa(tfidf_result, sample_corpus)


@pytest.fixture
def nmf_result(cc_model, tfidf_result, sample_corpus):
    """Pre-fit NMF ClassicalResult."""
    return cc_model.fit_nmf(tfidf_result, sample_corpus)


@pytest.fixture
def synthetic_bertopic_result(sample_corpus):
    """Minimal BERTopicResult-like stub for compare_all tests.

    Provides topic_keywords and output_dir without running the full BERTopic
    pipeline. Uses the sample_corpus vocabulary to produce coherent top words.
    """
    from dataclasses import dataclass, field
    from pathlib import Path

    @dataclass
    class _BERTopicResultStub:
        topic_keywords: dict
        output_dir: Path
        doc_topics: object = None
        embeddings_2d: object = None
        embeddings_full: object = None

    vocab = sample_corpus.vocab
    # Three synthetic "BERTopic" topics using corpus vocabulary
    topic_keywords = {
        0: {"keywords": list(vocab[:5]), "label_llm": "", "label_auto": "T0", "size": 4},
        1: {"keywords": list(vocab[3:8]), "label_llm": "", "label_auto": "T1", "size": 3},
        2: {"keywords": list(vocab[6:11]), "label_llm": "", "label_auto": "T2", "size": 3},
    }
    return _BERTopicResultStub(
        topic_keywords=topic_keywords,
        output_dir=Path("/tmp/stub_bertopic"),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTFIDF:
    """Tests for build_tfidf() vocabulary consistency."""

    def test_tfidf_vocabulary_subset(self, tfidf_result, sample_corpus):
        """At least 80% of TF-IDF vocabulary must appear in ProcessedCorpus.vocab.

        This is the primary vocabulary consistency check between Phase 1 and Phase 4.
        A lower threshold would indicate that build_tfidf is re-tokenizing from
        raw text rather than using the preprocessed token stream.
        """
        tfidf_vocab = set(tfidf_result.feature_names)
        corpus_vocab = set(sample_corpus.vocab)
        overlap = len(tfidf_vocab & corpus_vocab)
        pct = overlap / len(tfidf_vocab) if tfidf_vocab else 0
        assert pct >= 0.80, (
            f"TF-IDF vocab overlap with ProcessedCorpus.vocab is {pct:.1%} "
            f"(expected ≥80%). This indicates vocabulary inconsistency between "
            f"preprocessing and TF-IDF vectorization."
        )

    def test_matrix_shape(self, tfidf_result, sample_corpus):
        """Matrix rows must equal number of documents with tokenized text."""
        n_docs = len(sample_corpus.tokenized_docs)
        assert tfidf_result.matrix.shape[0] == n_docs
        assert tfidf_result.matrix.shape[1] == len(tfidf_result.feature_names)

    def test_uid_order_covers_all_docs(self, tfidf_result, sample_corpus):
        """uid_order must contain exactly the UIDs in tokenized_docs."""
        assert set(tfidf_result.uid_order) == set(sample_corpus.tokenized_docs.keys())


class TestLDA:
    """Tests for fit_lda()."""

    def test_lda_coherence_improves(self, cc_model, tfidf_result, sample_corpus):
        """Coherence at optimal n_topics must be ≥ coherence at n_topics_min.

        Validates that the grid search is doing useful work — the optimal point
        should not be worse than the starting point.
        """
        result = cc_model.fit_lda(tfidf_result, sample_corpus)
        n_min = cc_model.config.lda.n_topics_min
        min_coherence = float(np.mean(result.coherence_scores[n_min]))
        assert result.optimal_coherence_mean >= min_coherence - 1e-6, (
            f"Optimal coherence ({result.optimal_coherence_mean:.4f}) is worse than "
            f"coherence at n_topics_min ({min_coherence:.4f}). "
            f"Grid search did not improve over the baseline."
        )

    def test_doc_topic_rows_sum_to_one(self, lda_result):
        """Each row of LDA doc_topic_matrix must sum to ~1.0 (probability dist).

        This validates that LDA's topic proportions form a valid probability
        distribution over topics for each document.
        """
        row_sums = lda_result.doc_topic_matrix.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-4), (
            f"LDA doc_topic_matrix rows do not sum to 1.0. "
            f"Min sum: {row_sums.min():.6f}, max sum: {row_sums.max():.6f}."
        )

    def test_n_topics_in_range(self, lda_result, cc_config_fast):
        """Optimal n_topics must be within the configured grid search range."""
        n_min = cc_config_fast["lda"]["n_topics_min"]
        n_max = cc_config_fast["lda"]["n_topics_max"]
        assert n_min <= lda_result.n_topics <= n_max

    def test_top_words_covers_all_topics(self, lda_result):
        """top_words must have an entry for every topic."""
        for tid in range(lda_result.n_topics):
            assert tid in lda_result.top_words
            assert len(lda_result.top_words[tid]) > 0

    def test_doc_topics_df_structure(self, lda_result, sample_corpus):
        """doc_topics_df must have required columns and correct row count."""
        df = lda_result.doc_topics_df
        required_cols = {"uid", "topic_id", "topic_prob", "topic_label", "year"}
        assert required_cols.issubset(df.columns)
        assert len(df) == len(sample_corpus.tokenized_docs)


class TestNMF:
    """Tests for fit_nmf()."""

    def test_nmf_reconstruction_finite(self, nmf_result):
        """NMF reconstruction error must be a finite positive number.

        An infinite or NaN reconstruction error indicates numerical instability
        (e.g., zero-division, exploding gradients under the chosen init/solver).
        """
        recon = nmf_result.model.reconstruction_err_
        assert np.isfinite(recon), f"NMF reconstruction error is not finite: {recon}"
        assert recon > 0, f"NMF reconstruction error is zero or negative: {recon}"

    def test_nmf_doc_topic_nonnegative(self, nmf_result):
        """NMF doc_topic_matrix must be non-negative (NMF constraint)."""
        assert (nmf_result.doc_topic_matrix >= -1e-10).all(), (
            "NMF doc_topic_matrix contains negative values. "
            "This violates the non-negativity constraint."
        )

    def test_n_topics_in_range(self, nmf_result, cc_config_fast):
        """Optimal n_topics must be within the configured grid search range."""
        n_min = cc_config_fast["nmf"]["n_topics_min"]
        n_max = cc_config_fast["nmf"]["n_topics_max"]
        assert n_min <= nmf_result.n_topics <= n_max


class TestLSA:
    """Tests for fit_lsa()."""

    def test_lsa_top_words_per_topic(self, lsa_result):
        """Every LSA topic must have a non-empty top_words list."""
        for tid in range(lsa_result.n_topics):
            assert tid in lsa_result.top_words
            assert len(lsa_result.top_words[tid]) > 0, f"LSA topic {tid} has no top words"

    def test_lsa_doc_topic_shape(self, lsa_result, sample_corpus):
        """doc_topic_matrix must have shape (n_docs, n_topics)."""
        n_docs = len(sample_corpus.tokenized_docs)
        assert lsa_result.doc_topic_matrix.shape == (n_docs, lsa_result.n_topics)

    def test_lsa_doc_topic_nonnegative_after_norm(self, lsa_result):
        """After shift-normalisation, doc_topic_matrix must be in [0, 1]."""
        m = lsa_result.doc_topic_matrix
        assert m.min() >= -1e-9, f"doc_topic_matrix has negative values after norm: {m.min()}"
        assert m.max() <= 1.0 + 1e-9, f"doc_topic_matrix exceeds 1.0 after norm: {m.max()}"

    def test_lsa_n_topics_in_range(self, lsa_result, cc_config_fast):
        """Optimal n_topics must be within configured bounds."""
        n_min = cc_config_fast["lsa"]["n_topics_min"]
        n_max = cc_config_fast["lsa"]["n_topics_max"]
        assert n_min <= lsa_result.n_topics <= n_max

    def test_lsa_method_label(self, lsa_result):
        """ClassicalResult.method must be 'lsa'."""
        assert lsa_result.method == "lsa"


class TestMetrics:
    """Tests for _compute_topic_diversity, _irbo, and compare_all multi-metric output."""

    def test_topic_diversity_in_0_1(self, cc_model, lda_result):
        """Topic diversity must be in [0, 1]."""
        div = cc_model._compute_topic_diversity(lda_result.top_words, topn=5)
        assert 0.0 <= div <= 1.0, f"Diversity out of [0, 1]: {div}"

    def test_topic_diversity_max_with_unique_words(self, cc_model):
        """Diversity should be 1.0 when all topics use completely distinct words."""
        top_words = {0: ["a", "b", "c"], 1: ["d", "e", "f"], 2: ["g", "h", "i"]}
        div = cc_model._compute_topic_diversity(top_words, topn=3)
        assert abs(div - 1.0) < 1e-9, f"Expected diversity=1.0 for fully distinct words, got {div}"

    def test_irbo_identical_lists(self, cc_model):
        """IRBO of identical lists must be 1.0."""
        words = ["flow", "experience", "game", "challenge", "skill"]
        score = cc_model._irbo(words, words, topn=5)
        assert abs(score - 1.0) < 1e-9, f"IRBO of identical lists: expected 1.0, got {score}"

    def test_irbo_disjoint_lists(self, cc_model):
        """IRBO of completely disjoint lists must be 0.0."""
        a = ["flow", "experience", "game"]
        b = ["motivation", "reward", "intrinsic"]
        score = cc_model._irbo(a, b, topn=3)
        assert abs(score) < 1e-9, f"IRBO of disjoint lists: expected 0.0, got {score}"

    def test_irbo_in_0_1(self, cc_model, lda_result, nmf_result):
        """IRBO between any two topic word lists must be in [0, 1]."""
        for i in range(lda_result.n_topics):
            for j in range(nmf_result.n_topics):
                score = cc_model._irbo(
                    lda_result.top_words[i], nmf_result.top_words[j], topn=5
                )
                assert 0.0 <= score <= 1.0, (
                    f"IRBO({i},{j}) = {score} is outside [0, 1]"
                )

    def test_multi_metric_table_present(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result,
        sample_corpus, lsa_result
    ):
        """compare_all with lsa= should populate multi_metric_table with 4 rows."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus,
            lsa=lsa_result
        )
        assert not comparison.multi_metric_table.empty, "multi_metric_table is empty"
        methods = set(comparison.multi_metric_table["method"].str.lower())
        assert methods == {"lsa", "lda", "nmf", "bertopic"}
        assert len(comparison.multi_metric_table) == 4

    def test_multi_metric_columns(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result,
        sample_corpus, lsa_result
    ):
        """multi_metric_table must include all expected metric columns."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus,
            lsa=lsa_result
        )
        expected_cols = {"method", "n_topics", "c_v", "c_umass", "c_npmi", "diversity", "stability"}
        assert expected_cols.issubset(set(comparison.multi_metric_table.columns))


class TestComparison:
    """Tests for compare_all()."""

    def test_comparison_3_methods_without_lsa(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
    ):
        """Without lsa=, coherence_table must have exactly 3 rows: lda, nmf, bertopic."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        methods = set(comparison.coherence_table["method"].str.lower())
        assert methods == {"lda", "nmf", "bertopic"}, (
            f"Expected methods {{'lda', 'nmf', 'bertopic'}}, got {methods}."
        )
        assert len(comparison.coherence_table) == 3

    def test_comparison_4_methods_with_lsa(
        self, cc_model, lda_result, nmf_result, lsa_result,
        synthetic_bertopic_result, sample_corpus
    ):
        """With lsa= provided, coherence_table must have 4 rows including 'lsa'."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus,
            lsa=lsa_result
        )
        methods = set(comparison.coherence_table["method"].str.lower())
        assert "lsa" in methods, f"Expected 'lsa' in methods, got {methods}"
        assert len(comparison.coherence_table) == 4

    def test_jaccard_matrix_shape(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
    ):
        """overlap_matrix shape must be (lda.n_topics, n_bertopic_topics)."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        n_bt = len([t for t in synthetic_bertopic_result.topic_keywords if t != -1])
        assert comparison.overlap_matrix.shape == (lda_result.n_topics, n_bt), (
            f"Expected Jaccard matrix shape ({lda_result.n_topics}, {n_bt}), "
            f"got {comparison.overlap_matrix.shape}."
        )

    def test_jaccard_values_in_0_1(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
    ):
        """All Jaccard values must be in [0, 1]."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        vals = comparison.overlap_matrix.values
        assert (vals >= 0).all() and (vals <= 1).all(), (
            f"Jaccard values out of [0, 1] range: min={vals.min()}, max={vals.max()}"
        )

    def test_irbo_matrix_shape_and_range(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
    ):
        """IRBO matrix shape must be (nmf.n_topics, n_bertopic) and values in [0, 1]."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        assert not comparison.irbo_matrix.empty, "irbo_matrix is empty"
        n_bt = len([t for t in synthetic_bertopic_result.topic_keywords if t != -1])
        assert comparison.irbo_matrix.shape == (nmf_result.n_topics, n_bt)
        vals = comparison.irbo_matrix.values
        assert (vals >= 0).all() and (vals <= 1).all(), (
            f"IRBO values out of [0, 1]: min={vals.min()}, max={vals.max()}"
        )

    def test_agreement_summary_is_nonempty_string(
        self, cc_model, lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
    ):
        """agreement_summary must be a non-empty string."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        assert isinstance(comparison.agreement_summary, str)
        assert len(comparison.agreement_summary) > 50


class TestPersistence:
    """Tests for save_classical_outputs()."""

    def test_outputs_written_without_lsa(
        self,
        cc_model,
        tfidf_result,
        lda_result,
        nmf_result,
        synthetic_bertopic_result,
        sample_corpus,
        tmp_path,
    ):
        """Core output files must exist after save_classical_outputs() without LSA."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        output_dir = tmp_path / "classical_no_lsa"
        save_classical_outputs(
            nmf_result, tfidf_result,
            lda=lda_result, comparison=comparison, output_dir=output_dir,
        )

        expected_files = [
            "lda_doc_topics.parquet",
            "nmf_doc_topics.parquet",
            "lda_topic_words.json",
            "nmf_topic_words.json",
            "tfidf_matrix.npz",
            "tfidf_feature_names.json",
            "coherence_grid_lda.csv",
            "coherence_grid_nmf.csv",
            "comparison_report.json",
            "comparison_table.csv",
        ]
        for fname in expected_files:
            fpath = output_dir / fname
            assert fpath.exists(), f"Expected output file missing: {fname}"
            assert fpath.stat().st_size > 0, f"Output file is empty: {fname}"

    def test_outputs_written_with_lsa(
        self,
        cc_model,
        tfidf_result,
        lda_result,
        nmf_result,
        lsa_result,
        synthetic_bertopic_result,
        sample_corpus,
        tmp_path,
    ):
        """LSA files and multi-metric outputs must be written when lsa= is provided."""
        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus,
            lsa=lsa_result
        )
        output_dir = tmp_path / "classical_with_lsa"
        save_classical_outputs(
            nmf_result, tfidf_result,
            lda=lda_result, lsa=lsa_result,
            comparison=comparison, output_dir=output_dir,
        )

        lsa_files = [
            "lsa_doc_topics.parquet",
            "lsa_topic_words.json",
            "coherence_grid_lsa.csv",
        ]
        metric_files = [
            "multi_metric_table.csv",
            "irbo_matrix.csv",
        ]
        for fname in lsa_files + metric_files:
            fpath = output_dir / fname
            assert fpath.exists(), f"Expected file missing with lsa=: {fname}"
            assert fpath.stat().st_size > 0, f"File is empty: {fname}"

    def test_parquet_roundtrip(
        self,
        cc_model,
        tfidf_result,
        lda_result,
        nmf_result,
        synthetic_bertopic_result,
        sample_corpus,
        tmp_path,
    ):
        """lda_doc_topics.parquet must be readable and preserve row count."""
        import pandas as pd

        comparison = cc_model.compare_all(
            lda_result, nmf_result, synthetic_bertopic_result, sample_corpus
        )
        output_dir = tmp_path / "classical_rt"
        save_classical_outputs(
            nmf_result, tfidf_result,
            lda=lda_result, comparison=comparison, output_dir=output_dir,
        )

        df = pd.read_parquet(output_dir / "lda_doc_topics.parquet")
        assert len(df) == len(sample_corpus.tokenized_docs)
        assert "uid" in df.columns and "topic_id" in df.columns
