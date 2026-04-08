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
    """Active run_id — derived from the most recent meta_*.json."""
    processed = project_root / "data" / "processed"
    meta_files = sorted(processed.glob("meta_*.json"))
    if not meta_files:
        pytest.skip("No processed data found — run Parts 1-2 first")
    return meta_files[-1].stem.replace("meta_", "")


@pytest.fixture(scope="session")
def outputs_base(project_root: Path) -> Path:
    return project_root / "data" / "outputs"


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
