"""Tests for src/dashboard/utils/discovery.py.

Pure-function tests; no Streamlit involved.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.dashboard.utils.discovery import CorpusRegistry, RunInfo, discover_runs


def _scaffold_run(
    outputs_root: Path,
    run_id: str,
    *,
    bertopic: bool = True,
    classical: bool = False,
    cooccurrence: bool = False,
    consensus: bool = False,
    drift: bool = False,
    variants: tuple[str, ...] = (),
    summary: dict | None = None,
) -> Path:
    """Build a fake run folder with the requested track markers."""
    run_dir = outputs_root / run_id
    if bertopic:
        (run_dir / "bertopic").mkdir(parents=True)
        (run_dir / "bertopic" / "topic_keywords.json").write_text("{}")
    if classical:
        (run_dir / "classical").mkdir(parents=True)
        (run_dir / "classical" / "nmf_topic_words.json").write_text("{}")
    if cooccurrence:
        (run_dir / "cooccurrence").mkdir(parents=True)
        (run_dir / "cooccurrence" / "community_summary.json").write_text("[]")
    if consensus:
        (run_dir / "consensus").mkdir(parents=True)
        (run_dir / "consensus" / "consensus_summary.json").write_text("{}")
    if drift:
        (run_dir / "drift").mkdir(parents=True)
        (run_dir / "drift" / "drift_summary.json").write_text("{}")
    for v in variants:
        (run_dir / v).mkdir(parents=True)
        if v.startswith("bertopic_"):
            (run_dir / v / "topic_keywords.json").write_text("{}")
    if summary is not None:
        (run_dir / "run_summary.json").write_text(json.dumps(summary))
    return run_dir


class TestDiscoverRuns:
    def test_empty_outputs_returns_empty_registry(self, tmp_path: Path) -> None:
        reg = discover_runs(tmp_path / "outputs")
        assert reg.is_empty

    def test_single_bertopic_run_discovered(self, tmp_path: Path) -> None:
        _scaffold_run(tmp_path, "abc123def456", bertopic=True)
        reg = discover_runs(tmp_path)
        assert len(reg.runs) == 1
        r = reg.runs[0]
        assert r.run_id == "abc123def456"
        assert r.has_bertopic is True
        assert r.has_classical is False
        assert r.has_consensus is False

    def test_full_run_with_all_tracks(self, tmp_path: Path) -> None:
        _scaffold_run(
            tmp_path, "run1",
            bertopic=True, classical=True, cooccurrence=True,
            consensus=True, drift=True,
        )
        reg = discover_runs(tmp_path)
        r = reg.runs[0]
        assert r.has_bertopic
        assert r.has_classical
        assert r.has_cooccurrence
        assert r.has_consensus
        assert r.has_drift
        assert r.has_innovation_tracks
        assert set(r.production_tracks_available) == {"bertopic", "classical", "cooccurrence"}

    def test_variants_discovered(self, tmp_path: Path) -> None:
        _scaffold_run(
            tmp_path, "run1", bertopic=True,
            variants=("bertopic_specter2", "bertopic_minilm"),
        )
        reg = discover_runs(tmp_path)
        r = reg.runs[0]
        assert set(r.bertopic_variants) == {"bertopic_specter2", "bertopic_minilm"}

    def test_run_summary_metadata_extracted(self, tmp_path: Path) -> None:
        _scaffold_run(
            tmp_path, "run1", bertopic=True,
            summary={
                "label": "flow corpus (test)",
                "n_papers_ingested": 477,
                "year_range": [1976, 2026],
            },
        )
        reg = discover_runs(tmp_path)
        r = reg.runs[0]
        assert r.label == "flow corpus (test)"
        assert r.n_papers == 477
        assert r.year_min == 1976
        assert r.year_max == 2026
        assert "flow corpus (test)" in r.display_name

    def test_non_run_folder_skipped(self, tmp_path: Path) -> None:
        # An arbitrary folder with no track markers should NOT be discovered.
        (tmp_path / "not_a_run").mkdir()
        _scaffold_run(tmp_path, "real_run", bertopic=True)
        reg = discover_runs(tmp_path)
        assert len(reg.runs) == 1
        assert reg.runs[0].run_id == "real_run"

    def test_corrupt_summary_does_not_crash_discovery(self, tmp_path: Path) -> None:
        run_dir = _scaffold_run(tmp_path, "run1", bertopic=True)
        (run_dir / "run_summary.json").write_text("not json {{{ ")
        reg = discover_runs(tmp_path)
        assert len(reg.runs) == 1
        assert reg.runs[0].label is None  # gracefully None


class TestRegistryQueries:
    def test_by_id_finds_run(self, tmp_path: Path) -> None:
        _scaffold_run(tmp_path, "run1", bertopic=True)
        _scaffold_run(tmp_path, "run2", bertopic=True)
        reg = discover_runs(tmp_path)
        assert reg.by_id("run1") is not None
        assert reg.by_id("run2") is not None
        assert reg.by_id("nonexistent") is None
