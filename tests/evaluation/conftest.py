"""Shared fixtures for Part 5 evaluation tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the project root."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def config_path(project_root: Path) -> Path:
    """Path to config/evaluation.yaml."""
    p = project_root / "config" / "evaluation.yaml"
    if not p.exists():
        pytest.skip("config/evaluation.yaml not found")
    return p


@pytest.fixture(scope="session")
def run_id(project_root: Path) -> str:
    """Active run_id — picks the most recent run that has the full set of
    production tracks (bertopic + classical + cooccurrence) so the evaluation
    tests can actually compare models. Falls back to "any run with processed
    data" only when nothing has the full set.
    """
    processed = project_root / "data" / "processed"
    outputs = project_root / "data" / "outputs"
    meta_files = sorted(processed.glob("meta_*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not meta_files:
        pytest.skip("No processed data found — run Parts 1-2 first")

    # Prefer runs with bertopic + classical + cooccurrence (production set).
    for meta in meta_files:
        rid = meta.stem.replace("meta_", "")
        run_dir = outputs / rid
        if all((run_dir / t).is_dir() for t in ("bertopic", "classical", "cooccurrence")):
            return rid
    # No run has all three production tracks — skip rather than silently
    # returning the most recent (potentially partial) run, which would make
    # test_comparison assertions fail with a confusing "missing model"
    # error instead of a clear skip reason.
    pytest.skip(
        "No run has all three production tracks (bertopic + classical + "
        "cooccurrence). Run `litsynth run` to produce one."
    )


@pytest.fixture(scope="session")
def outputs_base(project_root: Path, run_id: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temporary outputs folder whose run folder links to the tracks of the real run.

    ``ModelComparator.run_all()`` writes ``<outputs_base>/<run_id>/evaluation/``. The tests read
    a real run, which may be one of the reported runs, and must never write into it.
    """
    base = tmp_path_factory.mktemp("outputs")
    (base / run_id).mkdir()
    for item in (project_root / "data" / "outputs" / run_id).iterdir():
        if item.name != "evaluation":
            (base / run_id / item.name).symlink_to(item, target_is_directory=item.is_dir())
    return base


@pytest.fixture(scope="session")
def processed_dir(project_root: Path) -> Path:
    return project_root / "data" / "processed"


@pytest.fixture(scope="session")
def run_dir(outputs_base: Path, run_id: str) -> Path:
    d = outputs_base / run_id
    if not d.exists():
        pytest.skip(f"Run directory not found: {d}")
    return d


# ---------------------------------------------------------------------------
# Small synthetic topic_words fixture (no I/O needed)
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_topic_words() -> dict[int, list[str]]:
    """Minimal topic_words dict for unit tests — no disk I/O."""
    return {
        0: ["flow", "experience", "challenge", "skill", "task", "concentration",
            "optimal", "autotelic", "engagement", "performance"],
        1: ["game", "player", "design", "motivation", "learning", "reward",
            "achievement", "level", "interaction", "play"],
        2: ["work", "employee", "productivity", "satisfaction", "intrinsic",
            "engagement", "burnout", "job", "control", "autonomy"],
    }


@pytest.fixture
def single_topic_words() -> dict[int, list[str]]:
    """Single topic — tests graceful handling of edge cases."""
    return {
        0: ["flow", "experience", "challenge", "skill", "task",
            "concentration", "optimal", "autotelic", "engagement", "performance"],
    }
