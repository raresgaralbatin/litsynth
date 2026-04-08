"""Part 5 — Interpretability evaluation (human-in-the-loop ratings).

This module supports an optional interactive rating session in which a
researcher reads the top words for each topic and assigns two scores:
  - coherence_rating (1–5): "Do these words belong together?"
  - interpretability_rating (1–5): "Could you name this topic?"

Ratings are saved to data/outputs/{run_id}/evaluation/interpretability_ratings.csv
and loaded in subsequent runs so they accumulate without re-rating.

Set interpretability.enabled: true in config/evaluation.yaml to run.

This module is interactive — it prompts via stdin/stdout and must be run
in a terminal, not inside a Jupyter kernel (use %run or subprocess).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)


@dataclass
class InterpretabilityConfig:
    """Validated subset of config/evaluation.yaml → interpretability section."""
    enabled: bool
    rater_id: str

    @classmethod
    def from_yaml(cls, config_path: Path) -> "InterpretabilityConfig":
        with config_path.open() as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        interp = raw.get("interpretability", {})
        return cls(
            enabled=interp.get("enabled", False),
            rater_id=interp.get("rater_id", "researcher_1"),
        )


@dataclass
class InterpretabilityResult:
    """Summary of human ratings for one model."""
    model_name: str
    mean_coherence_rating: float
    mean_interpretability_rating: float
    std_coherence_rating: float
    std_interpretability_rating: float
    n_topics_rated: int
    has_human_ratings: bool


_RATINGS_FILE = "interpretability_ratings.csv"
_RATINGS_COLS = [
    "model_name", "topic_id", "top_words",
    "coherence_rating", "interpretability_rating",
    "suggested_label", "rater_id", "timestamp",
]


class InterpretabilityEvaluator:
    """Run and load human interpretability ratings for topic models."""

    def __init__(
        self,
        config_path: Path,
        run_id: str,
        outputs_base: Path,
    ) -> None:
        self.cfg = InterpretabilityConfig.from_yaml(config_path)
        self.ratings_dir = outputs_base / run_id / "evaluation" / "interpretability"
        self.ratings_path = self.ratings_dir / _RATINGS_FILE

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_rating_session(
        self,
        model_name: str,
        topic_words: dict[int, list[str]],
    ) -> None:
        """Interactive terminal session to rate topic interpretability.

        Only runs when config interpretability.enabled = True.
        Skips topics that have already been rated by this rater_id.
        """
        if not self.cfg.enabled:
            log.info(
                "Interpretability ratings disabled (set enabled: true in "
                "config/evaluation.yaml to run a rating session)."
            )
            return

        existing = self._load_raw_ratings()
        already_rated = {
            (r["model_name"], int(r["topic_id"]))
            for r in existing
            if r["rater_id"] == self.cfg.rater_id
        }

        new_rows: list[dict[str, str]] = []
        filtered = {k: v for k, v in topic_words.items() if k != -1}
        to_rate = sorted(filtered.items())

        if not to_rate:
            log.warning("model=%s: no topics to rate", model_name)
            return

        skipped = sum(1 for tid, _ in to_rate if (model_name, tid) in already_rated)
        print(f"\n{'='*60}")
        print(f"Interpretability rating session — {model_name}")
        print(f"{len(to_rate)} topics | {skipped} already rated by {self.cfg.rater_id}")
        print("Rate 1–5 (1=poor, 5=excellent) | Press Enter to skip topic")
        print("='*60")

        for topic_id, words in to_rate:
            if (model_name, topic_id) in already_rated:
                continue

            print(f"\nTopic {topic_id}: {', '.join(words[:10])}")

            coh_str = input("  Coherence rating (1–5): ").strip()
            if not coh_str:
                continue
            interp_str = input("  Interpretability rating (1–5): ").strip()
            if not interp_str:
                continue
            label = input("  Suggested label (optional, Enter to skip): ").strip()

            try:
                coh_val = int(coh_str)
                interp_val = int(interp_str)
                if not (1 <= coh_val <= 5 and 1 <= interp_val <= 5):
                    print("  Invalid value — skipping")
                    continue
            except ValueError:
                print("  Not a number — skipping")
                continue

            new_rows.append({
                "model_name": model_name,
                "topic_id": str(topic_id),
                "top_words": "|".join(words[:10]),
                "coherence_rating": str(coh_val),
                "interpretability_rating": str(interp_val),
                "suggested_label": label,
                "rater_id": self.cfg.rater_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        if new_rows:
            self._append_ratings(new_rows)
            print(f"\nSaved {len(new_rows)} new ratings to {self.ratings_path}")

    def load_ratings(self, model_name: str) -> Any | None:
        """Load existing ratings for one model.

        Returns:
            pandas DataFrame or None if no ratings file exists.
        """
        import pandas as pd

        if not self.ratings_path.exists():
            return None

        df = pd.read_csv(self.ratings_path)
        df = df[df["model_name"] == model_name]
        return df if not df.empty else None

    def compute_summary(self, model_name: str) -> InterpretabilityResult:
        """Compute summary statistics from stored ratings for one model.

        Returns:
            InterpretabilityResult. has_human_ratings=False when no ratings
            exist — all score fields are 0.0 in that case.
        """
        import numpy as np

        df = self.load_ratings(model_name)
        if df is None or df.empty:
            return InterpretabilityResult(
                model_name=model_name,
                mean_coherence_rating=0.0,
                mean_interpretability_rating=0.0,
                std_coherence_rating=0.0,
                std_interpretability_rating=0.0,
                n_topics_rated=0,
                has_human_ratings=False,
            )

        coh = df["coherence_rating"].astype(float)
        interp = df["interpretability_rating"].astype(float)

        return InterpretabilityResult(
            model_name=model_name,
            mean_coherence_rating=round(float(coh.mean()), 4),
            mean_interpretability_rating=round(float(interp.mean()), 4),
            std_coherence_rating=round(float(coh.std()), 4),
            std_interpretability_rating=round(float(interp.std()), 4),
            n_topics_rated=len(df),
            has_human_ratings=True,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_raw_ratings(self) -> list[dict[str, str]]:
        """Load all existing raw rating rows."""
        if not self.ratings_path.exists():
            return []
        with self.ratings_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader)

    def _append_ratings(self, rows: list[dict[str, str]]) -> None:
        """Append new rating rows to the CSV (create if not exists)."""
        self.ratings_dir.mkdir(parents=True, exist_ok=True)
        write_header = not self.ratings_path.exists()
        with self.ratings_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_RATINGS_COLS)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
