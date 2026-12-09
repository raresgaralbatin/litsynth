"""Shared settings of the experiment scripts (config/experiments.yaml).

Tuning, stability and benchmark scripts read their seed list and search grid
from here, so two experiments that are meant to be comparable cannot silently
use different settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from litsynth.paths import CONFIG_DIR


@dataclass(frozen=True)
class ExperimentSettings:
    """Seeds and BERTopic search grid for multi-run experiments."""

    seeds: tuple[int, ...]
    bertopic_grid: dict[str, list[int]]


def load_experiment_settings(path: Path = CONFIG_DIR / "experiments.yaml") -> ExperimentSettings:
    """Parse config/experiments.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExperimentSettings(
        seeds=tuple(int(s) for s in raw["seeds"]),
        bertopic_grid={k: [int(v) for v in vals] for k, vals in raw["bertopic_grid"].items()},
    )
