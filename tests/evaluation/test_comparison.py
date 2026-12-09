"""Tests for src/litsynth/evaluation/comparison.py — ModelComparator."""

from __future__ import annotations

import pytest

from litsynth.evaluation.comparison import ComparisonReport, ModelComparator


@pytest.fixture(scope="module")
def comparator(config_path, run_id, outputs_base, processed_dir):
    return ModelComparator(
        config_path=config_path,
        run_id=run_id,
        outputs_base=outputs_base,
        processed_dir=processed_dir,
    )


@pytest.fixture(scope="module")
def discovered(comparator):
    return comparator.discover_models()


@pytest.fixture(scope="module")
def report(comparator, discovered):
    """Run full evaluation — cached at module scope (slow operation)."""
    return comparator.run_all(discovered)


# ---------------------------------------------------------------------------
# Discovery tests
# ---------------------------------------------------------------------------

class TestDiscoverModels:
    # Production set after the 2026-06-20 Q4 refactor: only NMF runs by
    # default (LDA + LSA are gated behind --research-classical). The eval
    # tests therefore expect the three production tracks; legacy runs that
    # still ship LDA/LSA are fine — they'd just produce extra entries.
    EXPECTED_MODELS = {"bertopic", "nmf", "cooccurrence"}

    def test_discover_finds_all_expected(self, discovered):
        found = {m.name for m in discovered}
        for expected in self.EXPECTED_MODELS:
            assert expected in found, f"Expected model '{expected}' not discovered"

    def test_discover_models_count(self, discovered):
        # Must find at least the 3 production-track models
        assert len(discovered) >= 3

    def test_descriptor_n_topics_positive(self, discovered):
        for desc in discovered:
            assert desc.n_topics > 0, f"Model '{desc.name}' has n_topics <= 0"

    def test_descriptor_track_valid(self, discovered):
        valid_tracks = {"bertopic", "classical", "cooccurrence", "llm"}
        for desc in discovered:
            assert desc.track in valid_tracks, \
                f"Model '{desc.name}' has invalid track '{desc.track}'"


# ---------------------------------------------------------------------------
# ComparisonReport structure
# ---------------------------------------------------------------------------

class TestComparisonReport:
    def test_report_is_comparison_report(self, report):
        assert isinstance(report, ComparisonReport)

    def test_ranked_models_length(self, report, discovered):
        assert len(report.ranked_models) == len(discovered)

    def test_best_model_is_top_ranked(self, report):
        assert report.best_model == report.ranked_models[0]

    def test_recommendation_nonempty(self, report):
        assert isinstance(report.recommendation, str)
        assert len(report.recommendation) > 50

    def test_comparison_table_required_columns(self, report):
        required = {"rank", "model", "n_topics", "composite_score"}
        missing = required - set(report.comparison_table.columns)
        assert not missing, f"Missing columns: {missing}"

    def test_comparison_table_row_count(self, report, discovered):
        assert len(report.comparison_table) == len(discovered)


# ---------------------------------------------------------------------------
# Composite score validity
# ---------------------------------------------------------------------------

class TestCompositeScore:
    def test_composite_score_range(self, report):
        """All composite scores must be in [0.0, 1.0]."""
        for ev in report.models:
            s = ev.composite_score
            assert 0.0 <= s <= 1.0, \
                f"Model '{ev.descriptor.name}' composite_score={s} out of range"

    def test_ranking_consistent_with_scores(self, report):
        """ranked_models must be sorted by composite_score descending."""
        score_map = {ev.descriptor.name: ev.composite_score for ev in report.models}
        scores_in_order = [score_map[name] for name in report.ranked_models]
        for i in range(len(scores_in_order) - 1):
            assert scores_in_order[i] >= scores_in_order[i + 1], \
                f"Ranking not monotone at position {i}"


# ---------------------------------------------------------------------------
# Coherence result validity
# ---------------------------------------------------------------------------

class TestCoherenceValidity:
    def test_c_v_scores_not_all_nan(self, report):
        """At least one model must have a valid (non-NaN) c_v score."""
        import math
        valid = [
            ev.coherence["c_v"].score
            for ev in report.models
            if "c_v" in ev.coherence and not math.isnan(ev.coherence["c_v"].score)
        ]
        assert len(valid) > 0, "All c_v scores are NaN — coherence evaluation failed"

    def test_per_topic_scores_non_empty(self, report):
        """At least one model should have per-topic coherence scores."""
        models_with_per_topic = [
            ev.descriptor.name
            for ev in report.models
            if ev.coherence.get("c_v") and ev.coherence["c_v"].per_topic_scores
        ]
        assert len(models_with_per_topic) > 0
