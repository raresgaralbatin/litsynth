"""Tests for src/evaluation/coherence.py — CoherenceEvaluator."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.evaluation.coherence import CoherenceEvaluator, CoherenceResult


# ---------------------------------------------------------------------------
# Helper: build an evaluator that uses real config but real outputs
# ---------------------------------------------------------------------------

def _make_evaluator(config_path, run_id, outputs_base, processed_dir):
    return CoherenceEvaluator(
        config_path=config_path,
        run_id=run_id,
        outputs_base=outputs_base,
        processed_dir=processed_dir,
    )


# ---------------------------------------------------------------------------
# Tests: load_topic_words — file format support
# ---------------------------------------------------------------------------

class TestLoadTopicWords:
    """load_topic_words() must succeed for one model from each track."""

    def test_load_bertopic(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        if not (run_dir / "bertopic" / "topic_keywords.json").exists():
            pytest.skip("BERTopic outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("bertopic")
        assert isinstance(words, dict)
        assert len(words) > 0
        assert all(isinstance(k, int) for k in words)
        assert all(isinstance(v, list) and len(v) > 0 for v in words.values())
        # Outlier -1 must be excluded
        assert -1 not in words

    def test_load_lda(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        if not (run_dir / "classical" / "lda_topic_words.json").exists():
            pytest.skip("LDA outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("lda")
        assert len(words) > 0

    def test_load_nmf(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        if not (run_dir / "classical" / "nmf_topic_words.json").exists():
            pytest.skip("NMF outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("nmf")
        assert len(words) > 0

    def test_load_lsa(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        if not (run_dir / "classical" / "lsa_topic_words.json").exists():
            pytest.skip("LSA outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("lsa")
        assert len(words) > 0

    def test_load_cooccurrence(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        if not (run_dir / "cooccurrence" / "community_summary.json").exists():
            pytest.skip("Cooccurrence outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("cooccurrence")
        assert len(words) > 0

    def test_unknown_model_raises(self, config_path, run_id, outputs_base, processed_dir):
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        with pytest.raises(ValueError, match="Unknown model"):
            ev.load_topic_words("nonexistent_model_xyz")


# ---------------------------------------------------------------------------
# Tests: compute() — score range and structure
# ---------------------------------------------------------------------------

class TestCompute:
    """compute() must return valid CoherenceResult."""

    def test_c_v_score_range(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        """c_v coherence must be in [0, 1]."""
        if not (run_dir / "classical" / "nmf_topic_words.json").exists():
            pytest.skip("NMF outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("nmf")
        result = ev.compute("nmf", words, metric="c_v")
        assert isinstance(result, CoherenceResult)
        assert not math.isnan(result.score), "c_v score should not be NaN"
        assert 0.0 <= result.score <= 1.0, f"c_v out of range: {result.score}"

    def test_per_topic_scores_count(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        """len(per_topic_scores) must equal n_topics_evaluated."""
        if not (run_dir / "classical" / "lda_topic_words.json").exists():
            pytest.skip("LDA outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("lda")
        result = ev.compute("lda", words, metric="c_v")
        assert result.n_topics_evaluated == len(result.per_topic_scores)

    def test_outlier_excluded(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        """Topic -1 must not appear in per_topic_scores."""
        if not (run_dir / "bertopic" / "topic_keywords.json").exists():
            pytest.skip("BERTopic outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("bertopic")
        result = ev.compute("bertopic", words, metric="c_v")
        assert -1 not in result.per_topic_scores

    def test_empty_topic_words_returns_zero(self, config_path, run_id, outputs_base, processed_dir):
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        result = ev.compute("dummy", {}, metric="c_v")
        assert result.score == 0.0
        assert result.n_topics_evaluated == 0


# ---------------------------------------------------------------------------
# Tests: compute_all_metrics()
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:
    """compute_all_metrics() must return results for all configured metrics."""

    def test_all_metrics_present(self, config_path, run_id, outputs_base, processed_dir, run_dir):
        if not (run_dir / "classical" / "nmf_topic_words.json").exists():
            pytest.skip("NMF outputs not found")
        ev = _make_evaluator(config_path, run_id, outputs_base, processed_dir)
        words = ev.load_topic_words("nmf")
        results = ev.compute_all_metrics("nmf", words)
        # All metrics from config must be present
        import yaml
        cfg = yaml.safe_load(config_path.read_text())
        expected_metrics = cfg["coherence"]["metrics"]
        for metric in expected_metrics:
            assert metric in results, f"Metric '{metric}' missing from results"
            assert isinstance(results[metric], CoherenceResult)
