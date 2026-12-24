"""Tests for src/litsynth/text_mining/diachronic.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from litsynth.text_mining.diachronic import (
    DiachronicAnalyzer,
    DiachronicSettings,
    load_cooc_concepts,
    save_diachronic_outputs,
)

# ---------------------------------------------------------------------------
# Minimal corpus stubs (avoid full ProcessedCorpus + Paper construction)
# ---------------------------------------------------------------------------

@dataclass
class _StubPaper:
    uid: str
    year: int | None


@dataclass
class _StubCorpus:
    papers: list[_StubPaper]
    tokenized_docs: dict[str, list[str]]


def _make_corpus(rows: list[tuple[str, int, list[str]]]) -> _StubCorpus:
    """Build a corpus stub from (uid, year, tokens) tuples."""
    papers = [_StubPaper(uid=u, year=y) for u, y, _ in rows]
    tokens = {u: t for u, _, t in rows}
    return _StubCorpus(papers=papers, tokenized_docs=tokens)


@pytest.fixture
def baseline_settings() -> DiachronicSettings:
    return DiachronicSettings(
        central_terms_by_dataset={"test": ["flow"]},
        auto_top_k_central_terms=3,
        window_size_years=2,  # tiny windows so the synthetic corpus has signal
        window_step_years=2,
        # The synthetic corpora below have 1–2 term papers per window; the
        # production floor of 5 (added 2026-09-03) would leave no baseline
        # window and make every cosine NaN. These tests exercise the drift
        # mechanics, not the baseline rule, so use the pre-2026-09-03 floor.
        min_baseline_df=1,
        top_k_neighbors=5,
        min_pmi=0.0,
        llm_enable=False,  # never call out from unit tests
    )


# ---------------------------------------------------------------------------
# Settings loader
# ---------------------------------------------------------------------------

def test_settings_from_yaml_loads_dataset_keyed_terms(tmp_path: Path):
    p = tmp_path / "diachronic.yaml"
    p.write_text(
        "central_terms:\n"
        "  csikszentmihalyi: [flow, autotelic]\n"
        "windows:\n"
        "  size_years: 3\n"
        "  step_years: 3\n"
        "neighbors:\n"
        "  top_k: 7\n"
        "llm:\n"
        "  enable: false\n",
        encoding="utf-8",
    )
    s = DiachronicSettings.from_yaml(p)
    assert s.central_terms_by_dataset == {
        "csikszentmihalyi": ["flow", "autotelic"]
    }
    assert s.window_size_years == 3
    assert s.top_k_neighbors == 7
    assert s.llm_enable is False


# ---------------------------------------------------------------------------
# Central terms resolution
# ---------------------------------------------------------------------------

def test_resolve_central_terms_uses_configured_when_in_vocab(baseline_settings):
    corpus = _make_corpus([("p1", 2000, ["flow", "challenge"])])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge", "autotelic"],
        settings=baseline_settings,
        dataset="test",
    )
    assert a.resolve_central_terms() == ["flow"]


def test_resolve_central_terms_drops_missing_from_vocab(baseline_settings):
    """Configured terms that don't exist in the cooc vocab must be dropped
    (otherwise the PMI row would be all-zero and cosine = NaN)."""
    baseline_settings.central_terms_by_dataset = {"test": ["flow", "nonexistent"]}
    corpus = _make_corpus([("p1", 2000, ["flow", "challenge"])])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge"],
        settings=baseline_settings,
        dataset="test",
    )
    assert a.resolve_central_terms() == ["flow"]


def test_resolve_central_terms_falls_back_to_auto_when_none_configured(baseline_settings):
    baseline_settings.central_terms_by_dataset = {}  # no dataset entry
    baseline_settings.auto_top_k_central_terms = 2
    corpus = _make_corpus([
        ("p1", 2000, ["flow", "challenge"]),
        ("p2", 2001, ["flow", "engagement"]),
        ("p3", 2002, ["flow", "challenge"]),
    ])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge", "engagement"],
        settings=baseline_settings,
        dataset="test",
    )
    terms = a.resolve_central_terms()
    # flow appears in 3 docs (most frequent), challenge in 2 → top-2
    assert terms[0] == "flow"
    assert len(terms) == 2


# ---------------------------------------------------------------------------
# Window construction
# ---------------------------------------------------------------------------

def test_build_windows_covers_corpus_year_range(baseline_settings):
    corpus = _make_corpus([
        ("p1", 2010, ["flow"]),
        ("p2", 2014, ["flow"]),
        ("p3", 2018, ["flow"]),
    ])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow"],
        settings=baseline_settings,  # size=2, step=2
        dataset="test",
    )
    windows = a.build_windows()
    # 2010..2018 with size=2, step=2: (2010,2012), (2012,2014), (2014,2016), (2016,2018), (2018,2020)
    assert windows[0] == (2010, 2012)
    assert windows[-1] == (2018, 2020)


# ---------------------------------------------------------------------------
# Analyze — drift detection
# ---------------------------------------------------------------------------

def test_baseline_self_similarity_is_one(baseline_settings):
    """The first non-empty window's cosine to baseline must be exactly 1.0.

    Need non-flow papers in each window so that p(flow) < 1 and PMI > 0;
    otherwise PPMI collapses to all zeros (a real edge case, not a bug,
    but it makes the cosine NaN).
    """
    corpus = _make_corpus([
        ("p1", 2000, ["flow", "challenge", "skill"]),
        ("p2", 2001, ["flow", "experience"]),
        ("p3", 2001, ["motivation"]),                    # non-flow paper
        ("p4", 2002, ["flow", "challenge"]),
        ("p5", 2003, ["flow", "engagement"]),
        ("p6", 2003, ["motivation", "engagement"]),      # non-flow paper
    ])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge", "skill", "experience",
                       "engagement", "motivation"],
        settings=baseline_settings,
        dataset="test",
    )
    result = a.analyze()
    flow_rows = result.summary[result.summary["term"] == "flow"].sort_values("window_start")
    first_nonempty = flow_rows[flow_rows["cosine_to_baseline"].notna()].iloc[0]
    assert first_nonempty["cosine_to_baseline"] == 1.0


def test_drift_detects_synthetic_meaning_shift(baseline_settings):
    """Synthetic corpus: ``flow`` co-occurs with set A early, set B late.
    Expect cosine_to_baseline to drop in the late window.

    Each window contains both flow-papers (with the neighbor set) and
    non-flow papers (otherwise p(flow) = 1 and all PMIs collapse to 0).
    """
    early_neighbors = [("a", "b"), ("b", "c"), ("a", "c")]
    late_neighbors = [("x", "y"), ("y", "z"), ("x", "z")]

    rows: list[tuple[str, int, list[str]]] = []
    # Early window (years 2000-2001): 3 flow papers + 3 non-flow papers
    for i, neigh in enumerate(early_neighbors):
        rows.append((f"ef{i}", 2000 + i % 2, ["flow", *neigh]))
    rows += [
        ("en0", 2000, ["a", "x"]),
        ("en1", 2001, ["b", "y"]),
        ("en2", 2001, ["c", "z"]),
    ]
    # Late window (years 2010-2011): same shape, disjoint neighbor set
    for i, neigh in enumerate(late_neighbors):
        rows.append((f"lf{i}", 2010 + i % 2, ["flow", *neigh]))
    rows += [
        ("ln0", 2010, ["a", "x"]),
        ("ln1", 2011, ["b", "y"]),
        ("ln2", 2011, ["c", "z"]),
    ]

    corpus = _make_corpus(rows)
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "a", "b", "c", "x", "y", "z"],
        settings=baseline_settings,
        dataset="test",
    )
    result = a.analyze()

    flow_rows = result.summary[result.summary["term"] == "flow"].sort_values("window_start")
    valid = [c for c in flow_rows["cosine_to_baseline"].tolist() if c is not None]
    assert len(valid) >= 2, f"need at least 2 non-empty windows, got {valid}"
    assert valid[0] == pytest.approx(1.0)
    assert min(valid) < 0.5, f"expected drift in some window, all cos={valid}"


def test_neighbors_contain_only_concepts_in_vocab(baseline_settings):
    corpus = _make_corpus([
        ("p1", 2000, ["flow", "challenge", "junk_not_in_vocab"]),
        ("p2", 2001, ["flow", "challenge"]),
    ])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge"],
        settings=baseline_settings,
        dataset="test",
    )
    result = a.analyze()
    if not result.neighbors.empty:
        assert set(result.neighbors["neighbor"]) <= {"flow", "challenge"}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_save_outputs_writes_expected_essential_files(baseline_settings, tmp_path: Path):
    # Mix in a non-flow paper per window so PPMI > 0 and the constellation
    # builder has something to plot. Without this, p(flow) = 1 → all PMIs
    # collapse to 0 → no viz file is written.
    corpus = _make_corpus([
        ("p1", 2000, ["flow", "challenge"]),
        ("p2", 2001, ["flow", "challenge", "skill"]),
        ("p3", 2002, ["flow", "skill"]),
        ("n1", 2000, ["motivation"]),
        ("n2", 2002, ["motivation"]),
    ])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge", "skill", "motivation"],
        settings=baseline_settings,
        dataset="test",
    )
    result = a.analyze()

    out = tmp_path / "diachronic"
    save_diachronic_outputs(result, out)

    expected = [
        out / "drift_summary.csv",
        out / "neighbors_by_year.csv",
        out / "manifest.json",
    ]
    for p in expected:
        assert p.exists(), f"missing: {p}"
    # narratives.md only when narratives non-empty (llm disabled → empty)
    assert not (out / "narratives.md").exists()
    # At least one constellation viz must exist (per term).
    viz_files = list((out / "viz").glob("neighbors_constellation_*.html"))
    assert viz_files, "expected at least one neighbors_constellation_*.html"
    # The deprecated rank-flow + drift_timeline files must NOT exist.
    assert not (out / "viz" / "drift_timeline.html").exists()
    assert not (out / "viz" / "neighbors_rankflow.html").exists()


# ---------------------------------------------------------------------------
# Vocab loader
# ---------------------------------------------------------------------------

def test_load_cooc_concepts_flattens_communities(tmp_path: Path):
    p = tmp_path / "community_summary.json"
    p.write_text(
        '{"communities": ['
        '  {"label": "a", "concepts": ["flow", "challenge"]},'
        '  {"label": "b", "concepts": ["skill", "challenge"]}'
        ']}',
        encoding="utf-8",
    )
    concepts = load_cooc_concepts(tmp_path)
    # Order preserved, no duplicates
    assert concepts == ["flow", "challenge", "skill"]


def test_load_cooc_concepts_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_cooc_concepts(tmp_path)


# ---------------------------------------------------------------------------
# LLM step — mock provider
# ---------------------------------------------------------------------------

def test_llm_step_returns_mock_when_disabled(baseline_settings):
    baseline_settings.llm_enable = False
    corpus = _make_corpus([
        ("p1", 2000, ["flow", "challenge"]),
        ("p2", 2001, ["flow", "challenge"]),
    ])
    a = DiachronicAnalyzer(
        corpus=corpus,
        cooc_concepts=["flow", "challenge"],
        settings=baseline_settings,
        dataset="test",
    )
    result = a.analyze()
    a.generate_narratives(result)
    # Disabled => placeholder per term
    assert "flow" in result.narratives
    assert "disabled" in result.narratives["flow"].lower()


# ---------------------------------------------------------------------------
# Tied neighbours
# ---------------------------------------------------------------------------

def test_tied_neighbours_keep_vocabulary_order(baseline_settings):
    """Neighbours with equal PPMI are listed in vocabulary order, on every platform."""
    # "flow" appears once with each other concept, so all three have the same PPMI.
    concepts = ["zeal", "flow", "apple", "mango", "other"]
    corpus = _make_corpus([
        ("p1", 2000, ["flow", "zeal", "apple", "mango"]), ("p2", 2000, ["other"]),
    ])
    result = DiachronicAnalyzer(
        corpus=corpus, cooc_concepts=concepts, settings=baseline_settings, dataset="test",
    ).analyze()
    assert result.neighbors["neighbor"].tolist() == ["zeal", "apple", "mango"]
