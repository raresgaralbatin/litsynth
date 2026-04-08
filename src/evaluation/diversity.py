"""Part 5 — Diversity evaluation.

Topic diversity measures how distinct a model's topics are from each other.
Two complementary metrics are computed:

1. Pairwise Jaccard diversity (Dieng et al., 2020 — adapted):
   For all pairs (i, j): Jaccard(top_words_i, top_words_j) = |A ∩ B| / |A ∪ B|
   diversity = mean(1 − Jaccard) across all pairs.
   Range [0, 1]. Higher = more distinct topic vocabularies (less redundancy).
   A model where all topics share the same words → diversity ≈ 0.
   A model where every topic has completely unique words → diversity = 1.

2. Proportion of unique words (Dieng et al., 2020 — original formulation):
   |unique words across all topic top-N lists| / (n_topics × topN).
   Range [0, 1]. Higher = less word repetition across topics.

Both metrics use the top-N words per topic (configurable in evaluation.yaml).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)


@dataclass
class DiversityConfig:
    """Validated subset of config/evaluation.yaml → diversity section."""
    topn: int

    @classmethod
    def from_yaml(cls, config_path: Path) -> "DiversityConfig":
        with config_path.open() as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        div = raw.get("diversity", {})
        return cls(topn=div.get("topn_for_diversity", 25))


@dataclass
class DiversityResult:
    """Diversity metrics for one model."""
    model_name: str
    pairwise_jaccard_diversity: float | None   # None if < 2 topics
    proportion_unique_words: float
    n_topics: int
    topn_used: int


class DiversityEvaluator:
    """Compute topic diversity metrics from topic top-word lists."""

    def __init__(self, config_path: Path) -> None:
        self.cfg = DiversityConfig.from_yaml(config_path)

    def compute(
        self,
        model_name: str,
        topic_words: dict[int, list[str]],
    ) -> DiversityResult:
        """Compute diversity metrics for one model.

        Args:
            model_name:  Model identifier string.
            topic_words: {topic_id: [word, ...]} — outlier topic -1 excluded.

        Returns:
            DiversityResult with pairwise Jaccard diversity and unique-word
            proportion. pairwise_jaccard_diversity is None for single-topic
            models (Jaccard pairwise is undefined with < 2 topics).
        """
        # Exclude BERTopic outlier cluster
        filtered = {k: v for k, v in topic_words.items() if k != -1}
        n_topics = len(filtered)
        topn = self.cfg.topn

        if n_topics == 0:
            return DiversityResult(model_name, None, 0.0, 0, topn)

        # Truncate to topN
        truncated: dict[int, list[str]] = {
            k: v[:topn] for k, v in filtered.items()
        }

        # --- Metric 2: proportion unique words ---
        all_words = [w for words in truncated.values() for w in words]
        total = n_topics * topn
        proportion_unique = len(set(all_words)) / total if total > 0 else 0.0

        # --- Metric 1: pairwise Jaccard diversity ---
        if n_topics < 2:
            jaccard_div: float | None = None
        else:
            topic_sets = [set(truncated[k]) for k in sorted(truncated)]
            n = len(topic_sets)
            jaccard_sum = 0.0
            n_pairs = 0
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = topic_sets[i], topic_sets[j]
                    union = a | b
                    jaccard = len(a & b) / len(union) if union else 0.0
                    jaccard_sum += 1.0 - jaccard   # diversity = 1 - similarity
                    n_pairs += 1
            jaccard_div = round(jaccard_sum / n_pairs, 6) if n_pairs > 0 else None

        log.info(
            "model=%s n_topics=%d jaccard_div=%s unique_words=%.4f",
            model_name, n_topics,
            f"{jaccard_div:.4f}" if jaccard_div is not None else "N/A",
            proportion_unique,
        )

        return DiversityResult(
            model_name=model_name,
            pairwise_jaccard_diversity=jaccard_div,
            proportion_unique_words=round(proportion_unique, 6),
            n_topics=n_topics,
            topn_used=topn,
        )
