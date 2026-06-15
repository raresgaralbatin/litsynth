"""Discover the runs and artefacts available on disk.

A "run" is a folder under data/outputs/ named by its sha256-derived run_id
(see CLAUDE.md §3). For each run we report which tracks were executed
(bertopic / classical / cooccurrence / consensus / drift) and which variant
subfolders exist, so the dashboard can adapt its UI to what the user
actually has.

Pure functions; no Streamlit dependency. Tested independently in
tests/dashboard/test_discovery.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


# canonical track subfolder names produced by the pipeline
PRODUCTION_TRACKS = ("cooccurrence", "bertopic", "classical")
INNOVATION_TRACKS = ("consensus", "drift")


@dataclass(frozen=True)
class RunInfo:
    """Information about a single run folder."""

    run_id: str
    path: Path
    has_bertopic: bool
    has_classical: bool
    has_cooccurrence: bool
    has_consensus: bool
    has_drift: bool
    bertopic_variants: tuple[str, ...] = ()
    cooccurrence_variants: tuple[str, ...] = ()
    classical_variants: tuple[str, ...] = ()
    label: str | None = None  # dataset name from run_summary.json if available
    n_papers: int | None = None
    year_min: int | None = None
    year_max: int | None = None

    @property
    def display_name(self) -> str:
        """Human-friendly label for dropdowns."""
        if self.label:
            return f"{self.label}  [{self.run_id}]"
        return self.run_id

    @property
    def has_innovation_tracks(self) -> bool:
        return self.has_consensus or self.has_drift

    @property
    def production_tracks_available(self) -> tuple[str, ...]:
        out = []
        if self.has_cooccurrence:
            out.append("cooccurrence")
        if self.has_bertopic:
            out.append("bertopic")
        if self.has_classical:
            out.append("classical")
        return tuple(out)


@dataclass(frozen=True)
class CorpusRegistry:
    """All runs discovered on disk."""

    runs: tuple[RunInfo, ...] = field(default_factory=tuple)

    def by_id(self, run_id: str) -> RunInfo | None:
        for r in self.runs:
            if r.run_id == run_id:
                return r
        return None

    @property
    def is_empty(self) -> bool:
        return not self.runs


def discover_runs(outputs_root: Path) -> CorpusRegistry:
    """Walk data/outputs/ and build the registry.

    Filters out non-run folders (anything without at least one of the
    canonical track subfolders).
    """
    if not outputs_root.exists():
        return CorpusRegistry()
    runs: list[RunInfo] = []
    for child in sorted(outputs_root.iterdir()):
        if not child.is_dir():
            continue
        info = _inspect_run(child)
        if info is not None:
            runs.append(info)
    return CorpusRegistry(runs=tuple(runs))


def _inspect_run(run_dir: Path) -> RunInfo | None:
    """Return RunInfo for a run dir, or None if it doesn't look like one."""
    has_bertopic = (run_dir / "bertopic" / "topic_keywords.json").exists()
    has_classical = (run_dir / "classical").is_dir() and any(
        (run_dir / "classical").glob("*_topic_words.json")
    )
    has_cooccurrence = (run_dir / "cooccurrence" / "community_summary.json").exists()
    if not (has_bertopic or has_classical or has_cooccurrence):
        return None

    has_consensus = (run_dir / "consensus" / "consensus_summary.json").exists()
    has_drift = (run_dir / "drift" / "drift_summary.json").exists()

    bertopic_variants = tuple(
        sorted(
            p.name for p in run_dir.glob("bertopic_*")
            if p.is_dir() and p.name != "bertopic"
        )
    )
    cooccurrence_variants = tuple(
        sorted(
            p.name for p in run_dir.glob("cooccurrence_*")
            if p.is_dir() and p.name != "cooccurrence"
        )
    )
    classical_variants = tuple(
        sorted(
            p.name for p in run_dir.glob("classical_*")
            if p.is_dir() and p.name != "classical"
        )
    )

    label, n_papers, year_min, year_max = _read_run_summary(run_dir)

    return RunInfo(
        run_id=run_dir.name,
        path=run_dir,
        has_bertopic=has_bertopic,
        has_classical=has_classical,
        has_cooccurrence=has_cooccurrence,
        has_consensus=has_consensus,
        has_drift=has_drift,
        bertopic_variants=bertopic_variants,
        cooccurrence_variants=cooccurrence_variants,
        classical_variants=classical_variants,
        label=label,
        n_papers=n_papers,
        year_min=year_min,
        year_max=year_max,
    )


def _read_run_summary(run_dir: Path) -> tuple[str | None, int | None, int | None, int | None]:
    """Extract label / paper count / year range from run_summary.json if present."""
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return None, None, None, None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, None, None, None
    label = data.get("label")
    n = data.get("n_papers_ingested")
    yr = data.get("year_range")
    year_min, year_max = (None, None)
    if isinstance(yr, list) and len(yr) == 2:
        try:
            year_min, year_max = int(yr[0]), int(yr[1])
        except (TypeError, ValueError):
            pass
    return label, n, year_min, year_max
