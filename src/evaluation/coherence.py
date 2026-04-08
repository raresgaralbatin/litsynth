"""Part 5 — Coherence evaluation.

This is the ONLY place in the codebase where gensim CoherenceModel is
invoked for final, authoritative evaluation. The per-seed coherence computed
during Part 3 grid search (in classical.py) is a fitting criterion used to
select the optimal n_topics — it is NOT the final evaluation metric.

This module reads saved output files (topic_keywords.json, *_topic_words.json,
community_summary.json) and the ProcessedCorpus tokenized_docs as the reference
corpus. Every model is scored against the same reference corpus under the same
settings — this is the critical condition for valid cross-model comparison.

Supported model output formats (all in data/outputs/{run_id}/):
  bertopic      → bertopic/topic_keywords.json
  lda/nmf/lsa   → classical/{method}_topic_words.json
  cooccurrence  → cooccurrence/community_summary.json
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CoherenceConfig:
    """Validated subset of config/evaluation.yaml → coherence section."""
    metrics: list[str]
    topn: int
    processes: int

    @classmethod
    def from_yaml(cls, config_path: Path) -> "CoherenceConfig":
        """Load from evaluation.yaml."""
        with config_path.open() as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        coh = raw.get("coherence", {})
        return cls(
            metrics=coh.get("metrics", ["c_v", "c_npmi", "u_mass"]),
            topn=coh.get("topn", 10),
            processes=coh.get("processes", 1),
        )


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CoherenceResult:
    """Per-model, per-metric coherence result."""
    model_name: str
    metric: str
    score: float                          # mean coherence across all topics
    per_topic_scores: dict[int, float]    # {topic_id: score}
    n_topics_evaluated: int
    topn_used: int


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class CoherenceEvaluator:
    """Compute gensim coherence metrics for any topic model output.

    Instantiate once per run; it caches the gensim Dictionary and
    tokenized_docs after first use to avoid redundant I/O.
    """

    def __init__(
        self,
        config_path: Path,
        run_id: str,
        outputs_base: Path,
        processed_dir: Path,
    ) -> None:
        """Initialise evaluator.

        Args:
            config_path:   Path to config/evaluation.yaml.
            run_id:        The run identifier (sha256[:12]).
            outputs_base:  data/outputs/ directory.
            processed_dir: data/processed/ directory (for tokenized_docs).
        """
        self.cfg = CoherenceConfig.from_yaml(config_path)
        self.run_id = run_id
        self.run_dir = outputs_base / run_id
        self.processed_dir = processed_dir

        self._tokenized_docs: list[list[str]] | None = None
        self._gensim_dict: Any = None   # gensim.corpora.Dictionary, built lazily

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        model_name: str,
        topic_words: dict[int, list[str]],
        metric: str = "c_v",
    ) -> CoherenceResult:
        """Compute a single coherence metric for one model.

        Args:
            model_name:  Identifier string (e.g. "lda", "bertopic").
            topic_words: {topic_id: [word1, word2, ...]} — outlier topic -1
                         is excluded automatically.
            metric:      Gensim coherence metric name.

        Returns:
            CoherenceResult with mean score and per-topic breakdown.
        """
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel

        # Remove BERTopic outlier cluster
        filtered = {k: v for k, v in topic_words.items() if k != -1}
        if not filtered:
            log.warning("model=%s: no topics after filtering outlier -1", model_name)
            return CoherenceResult(model_name, metric, 0.0, {}, 0, self.cfg.topn)

        tokenized = self._load_tokenized_docs()
        if self._gensim_dict is None:
            self._gensim_dict = Dictionary(tokenized)

        topic_ids_sorted = sorted(filtered)
        topics_list = [filtered[k][: self.cfg.topn] for k in topic_ids_sorted]

        try:
            cm = CoherenceModel(
                topics=topics_list,
                texts=tokenized,
                dictionary=self._gensim_dict,
                coherence=metric,
                topn=self.cfg.topn,
                processes=self.cfg.processes,
            )
            mean_score = float(cm.get_coherence())
            try:
                per_topic_raw = cm.get_coherence_per_topic()
                per_topic = {
                    topic_ids_sorted[i]: round(float(s), 4)
                    for i, s in enumerate(per_topic_raw)
                }
            except Exception:
                # Some metrics don't support per-topic breakdown
                per_topic = {tid: mean_score for tid in topic_ids_sorted}
        except Exception as exc:
            log.warning("model=%s metric=%s failed: %s", model_name, metric, exc)
            return CoherenceResult(
                model_name, metric, float("nan"),
                {tid: float("nan") for tid in topic_ids_sorted},
                len(topic_ids_sorted), self.cfg.topn,
            )

        return CoherenceResult(
            model_name=model_name,
            metric=metric,
            score=round(mean_score, 6),
            per_topic_scores=per_topic,
            n_topics_evaluated=len(topic_ids_sorted),
            topn_used=self.cfg.topn,
        )

    def compute_all_metrics(
        self,
        model_name: str,
        topic_words: dict[int, list[str]],
    ) -> dict[str, CoherenceResult]:
        """Compute all configured metrics for one model.

        Returns:
            {metric_name: CoherenceResult}
        """
        results: dict[str, CoherenceResult] = {}
        for metric in self.cfg.metrics:
            results[metric] = self.compute(model_name, topic_words, metric)
            log.info(
                "model=%s metric=%s score=%.4f (n_topics=%d)",
                model_name, metric,
                results[metric].score,
                results[metric].n_topics_evaluated,
            )
        return results

    def load_topic_words(self, model_name: str) -> dict[int, list[str]]:
        """Load topic top-words from the saved output file for a given model.

        Supports all output formats produced by Parts 3A–3D:
          bertopic      → bertopic/topic_keywords.json
          lda/nmf/lsa   → classical/{model_name}_topic_words.json
          cooccurrence  → cooccurrence/community_summary.json

        Returns:
            {topic_id (int): [word, ...]} with topic_id -1 excluded.

        Raises:
            FileNotFoundError: If the expected file is missing.
            ValueError: If the file format is unrecognised.
        """
        model_name_lower = model_name.lower()

        if model_name_lower == "bertopic":
            return self._load_bertopic_words()

        if model_name_lower in ("lda", "nmf", "lsa"):
            return self._load_classical_words(model_name_lower)

        if model_name_lower == "cooccurrence":
            return self._load_cooccurrence_words()

        raise ValueError(
            f"Unknown model '{model_name}'. "
            "Expected one of: bertopic, lda, nmf, lsa, cooccurrence."
        )

    # ------------------------------------------------------------------
    # Private helpers — file loaders
    # ------------------------------------------------------------------

    def _load_bertopic_words(self) -> dict[int, list[str]]:
        """Load from bertopic/topic_keywords.json.

        Format: {str(topic_id): {keywords: [word, ...], ...}}
        Keywords may contain spaces ("social media") — normalised to
        underscore ("social_media") for consistency with preprocessed vocab.
        """
        path = self.run_dir / "bertopic" / "topic_keywords.json"
        if not path.exists():
            raise FileNotFoundError(f"BERTopic topic_keywords.json not found: {path}")

        raw: dict[str, Any] = json.loads(path.read_text())
        result: dict[int, list[str]] = {}
        for key, val in raw.items():
            tid = int(key)
            if tid == -1:
                continue
            words = [w.replace(" ", "_") for w in val.get("keywords", [])]
            result[tid] = words
        return result

    def _load_classical_words(self, method: str) -> dict[int, list[str]]:
        """Load from classical/{method}_topic_words.json.

        Format: {str(topic_id): {top_words: [word, ...], ...}}
        """
        path = self.run_dir / "classical" / f"{method}_topic_words.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Classical topic_words not found for method '{method}': {path}"
            )

        raw: dict[str, Any] = json.loads(path.read_text())
        result: dict[int, list[str]] = {}
        for key, val in raw.items():
            tid = int(key)
            words = val.get("top_words", [])
            result[tid] = words
        return result

    def _load_cooccurrence_words(self) -> dict[int, list[str]]:
        """Load from cooccurrence/community_summary.json.

        Format: [{id, top_concepts: [word, ...]}, ...]
        """
        path = self.run_dir / "cooccurrence" / "community_summary.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Cooccurrence community_summary.json not found: {path}"
            )

        raw: list[dict[str, Any]] = json.loads(path.read_text())
        result: dict[int, list[str]] = {}
        for community in raw:
            tid = int(community["id"])
            words = community.get("top_concepts", [])
            result[tid] = words
        return result

    def _load_tokenized_docs(self) -> list[list[str]]:
        """Load tokenized_docs from ProcessedCorpus cache (lazy, cached)."""
        if self._tokenized_docs is not None:
            return self._tokenized_docs

        from src.ingestion.base import ProcessedCorpus

        meta_files = sorted(self.processed_dir.glob("meta_*.json"))
        if not meta_files:
            raise FileNotFoundError(
                f"No meta_*.json found in {self.processed_dir}. "
                "Run Part 1 (ingestion) and Part 2 (preprocessing) first."
            )
        corpus = ProcessedCorpus.load(self.run_id, self.processed_dir)
        self._tokenized_docs = list(corpus.tokenized_docs.values())
        log.info(
            "Loaded %d tokenized documents for coherence reference corpus",
            len(self._tokenized_docs),
        )
        return self._tokenized_docs
