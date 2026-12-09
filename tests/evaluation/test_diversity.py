"""Tests for src/litsynth/evaluation/diversity.py — DiversityEvaluator."""

from __future__ import annotations

import pytest

from litsynth.evaluation.diversity import DiversityEvaluator, DiversityResult


@pytest.fixture
def evaluator(config_path):
    return DiversityEvaluator(config_path)


class TestDiversityRange:
    """Diversity metrics must stay within valid ranges."""

    def test_jaccard_diversity_range(self, evaluator, synthetic_topic_words):
        result = evaluator.compute("test", synthetic_topic_words)
        assert isinstance(result, DiversityResult)
        jd = result.pairwise_jaccard_diversity
        assert jd is not None
        assert 0.0 <= jd <= 1.0, f"Jaccard diversity out of range: {jd}"

    def test_unique_words_range(self, evaluator, synthetic_topic_words):
        result = evaluator.compute("test", synthetic_topic_words)
        uw = result.proportion_unique_words
        assert 0.0 <= uw <= 1.0, f"Unique words proportion out of range: {uw}"

    def test_identical_topics_diversity_zero(self, evaluator):
        """Topics with identical words → Jaccard diversity = 0."""
        same_words = ["flow", "experience", "challenge", "skill", "task",
                      "concentration", "optimal", "autotelic", "engagement", "performance"]
        topic_words = {0: same_words, 1: same_words, 2: same_words}
        result = evaluator.compute("test_identical", topic_words)
        assert result.pairwise_jaccard_diversity == pytest.approx(0.0, abs=1e-6)

    def test_completely_distinct_topics_diversity_one(self, evaluator):
        """Topics with no shared words → Jaccard diversity = 1."""
        topic_words = {
            0: ["alpha", "beta", "gamma", "delta", "epsilon",
                "zeta", "eta", "theta", "iota", "kappa"],
            1: ["one", "two", "three", "four", "five",
                "six", "seven", "eight", "nine", "ten"],
        }
        result = evaluator.compute("test_distinct", topic_words)
        assert result.pairwise_jaccard_diversity == pytest.approx(1.0, abs=1e-6)


class TestSingleTopic:
    """Single-topic model must be handled gracefully."""

    def test_single_topic_jaccard_is_none(self, evaluator, single_topic_words):
        result = evaluator.compute("single", single_topic_words)
        # Pairwise Jaccard is undefined for < 2 topics
        assert result.pairwise_jaccard_diversity is None

    def test_single_topic_unique_words_valid(self, evaluator, single_topic_words):
        result = evaluator.compute("single", single_topic_words)
        assert 0.0 <= result.proportion_unique_words <= 1.0

    def test_single_topic_n_topics(self, evaluator, single_topic_words):
        result = evaluator.compute("single", single_topic_words)
        assert result.n_topics == 1


class TestOutlierExclusion:
    """Topic -1 (BERTopic outlier) must be excluded."""

    def test_outlier_excluded_from_count(self, evaluator):
        topic_words = {
            -1: ["noise", "outlier", "misc", "other", "uncategorised",
                 "random", "junk", "garbage", "unrelated", "stuff"],
            0: ["flow", "experience", "challenge", "skill", "task",
                "concentration", "optimal", "autotelic", "engagement", "performance"],
            1: ["game", "player", "design", "motivation", "learning",
                "reward", "achievement", "level", "interaction", "play"],
        }
        result = evaluator.compute("bertopic_test", topic_words)
        # Only 2 real topics — Jaccard is defined
        assert result.n_topics == 2
        assert result.pairwise_jaccard_diversity is not None
