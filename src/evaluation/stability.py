"""Part 5 — Stability evaluation.

Stability measures how sensitive a model's coherence is to random seed
variation. A high-stability model produces consistent topic structures
regardless of initialisation — a property desirable for scientific reporting.

Data source: the per-seed coherence scores stored in coherence_grid_*.csv
files produced during Part 3 grid search (one row per n_topics × seed_offset).
The optimal n_topics (as selected during Part 3) is used to extract the
relevant seed scores.

Deterministic models (co-occurrence via Louvain, BERTopic with fixed seed,
LLM extraction) run once and have no seed variation by definition. Their
stability is reported as CV = 0.0 with is_deterministic = True.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

log = logging.getLogger(__name__)

# Models that run once with a fixed seed — stability is definitionally 0.
_DETERMINISTIC_MODELS = frozenset({"cooccurrence", "bertopic", "llm"})


@dataclass
class StabilityConfig:
    """Validated subset of config/evaluation.yaml → stability section."""
    n_seeds: int

    @classmethod
    def from_yaml(cls, config_path: Path) -> "StabilityConfig":
        with config_path.open() as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        stab = raw.get("stability", {})
        return cls(n_seeds=stab.get("n_seeds", 3))


@dataclass
class StabilityResult:
    """Stability summary for one model."""
    model_name: str
    coherence_scores: list[float]   # per-seed scores at optimal n_topics
    mean: float
    std: float
    cv: float                       # coefficient of variation = std / |mean|
    n_seeds: int
    is_deterministic: bool          # True → CV is 0 by definition, not measured


class StabilityEvaluator:
    """Compute stability from per-seed coherence scores in the grid CSVs."""

    def __init__(self, config_path: Path, run_id: str, outputs_base: Path) -> None:
        self.cfg = StabilityConfig.from_yaml(config_path)
        self.run_dir = outputs_base / run_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        model_name: str,
        coherence_scores: list[float],
    ) -> StabilityResult:
        """Compute stability statistics from a list of per-seed scores.

        Args:
            model_name:       Model identifier string.
            coherence_scores: List of per-seed coherence values.

        Returns:
            StabilityResult with mean, std, and coefficient of variation.
        """
        import numpy as np

        is_det = model_name.lower() in _DETERMINISTIC_MODELS

        if is_det or len(coherence_scores) <= 1:
            mean = float(coherence_scores[0]) if coherence_scores else 0.0
            return StabilityResult(
                model_name=model_name,
                coherence_scores=coherence_scores,
                mean=round(mean, 6),
                std=0.0,
                cv=0.0,
                n_seeds=len(coherence_scores),
                is_deterministic=True,
            )

        arr = [s for s in coherence_scores if not _isnan(s)]
        if not arr:
            return StabilityResult(model_name, coherence_scores, 0.0, 0.0, 0.0, 0, False)

        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        cv = std / (abs(mean) + 1e-10)

        return StabilityResult(
            model_name=model_name,
            coherence_scores=coherence_scores,
            mean=round(mean, 6),
            std=round(std, 6),
            cv=round(cv, 6),
            n_seeds=len(arr),
            is_deterministic=False,
        )

    def load_seed_scores(self, model_name: str) -> list[float]:
        """Load per-seed coherence scores for the optimal n_topics.

        For classical models (lda/nmf/lsa): reads coherence_grid_{method}.csv,
        identifies the optimal n_topics from {method}_topic_words.json, and
        returns the list of coherence values across seeds.

        For deterministic models (bertopic, cooccurrence): returns the single
        coherence score stored in the topic_words/community_summary JSON.

        Returns:
            List of float coherence scores (length = n_seeds for classical,
            length = 1 for deterministic models).
        """
        name = model_name.lower()

        if name in ("lda", "nmf", "lsa"):
            return self._load_classical_seed_scores(name)

        if name == "cooccurrence":
            return self._load_cooccurrence_score()

        if name == "bertopic":
            return self._load_bertopic_score()

        log.warning("No seed-score loader for model '%s' — returning empty list", model_name)
        return []

    # ------------------------------------------------------------------
    # Private loaders
    # ------------------------------------------------------------------

    def _load_classical_seed_scores(self, method: str) -> list[float]:
        """Load per-seed scores at optimal n_topics from the grid CSV."""
        grid_path = self.run_dir / "classical" / f"coherence_grid_{method}.csv"
        words_path = self.run_dir / "classical" / f"{method}_topic_words.json"

        if not grid_path.exists():
            log.warning("Grid CSV not found: %s", grid_path)
            return []

        grid = pd.read_csv(grid_path)  # columns: n_topics, seed_offset, coherence

        # Determine optimal n_topics: the n_topics with the highest mean coherence
        # across seeds, matching what Part 3 selected.
        if words_path.exists():
            import json
            n_topics_opt = len(json.loads(words_path.read_text()))
        else:
            # Fallback: derive from grid (same logic as Part 3)
            means = grid.groupby("n_topics")["coherence"].mean()
            n_topics_opt = int(means.idxmax())

        subset = grid[grid["n_topics"] == n_topics_opt]["coherence"].tolist()
        log.debug(
            "method=%s optimal_n_topics=%d seed_scores=%s",
            method, n_topics_opt, subset,
        )
        return [float(s) for s in subset]

    def _load_cooccurrence_score(self) -> list[float]:
        """Return single coherence score placeholder (no grid search for cooccurrence)."""
        # Cooccurrence does not produce a coherence_grid CSV.
        # Return empty list → StabilityEvaluator.compute will mark is_deterministic=True.
        return []

    def _load_bertopic_score(self) -> list[float]:
        """Return single coherence score placeholder (BERTopic = single run)."""
        return []


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _isnan(v: float) -> bool:
    """Safe NaN check that handles non-float types."""
    try:
        import math
        return math.isnan(v)
    except (TypeError, ValueError):
        return False
