"""Part 5 — Model comparison aggregator.

ModelComparator is the entry point for Part 5. It:
1. Discovers all available topic models by scanning data/outputs/{run_id}/.
2. Runs all evaluators (coherence, stability, diversity, interpretability).
3. Computes a composite score for each model.
4. Produces a ComparisonReport with the definitive ranking table.
5. Saves all outputs to data/outputs/{run_id}/evaluation/.

Composite score formula (documented here and in config/evaluation.yaml):

  composite = (
      0.40 × coherence[primary_metric].score     # most externally validated
    + 0.25 × (1 − stability.cv)                  # lower variance = better
    + 0.25 × diversity.pairwise_jaccard_diversity # higher = more distinct topics
    + 0.10 × (interpretability.mean_coherence_rating / 5.0
              if has_human_ratings else 0.0)       # drops to 0 if not rated
  )

  Weights sum to 1.0 when human ratings are present. When absent, the 0.10
  weight for the human factor is dropped — the remaining weights are NOT
  renormalized. This means composite scores are slightly deflated (max ≈ 0.90)
  for all models when no ratings exist, but the relative ranking between
  models remains fully valid.

Model discovery:
  Scans data/outputs/{run_id}/ for files matching known output patterns:
    bertopic/doc_topics.parquet            → model "bertopic"
    classical/lda_doc_topics.parquet       → model "lda"
    classical/nmf_doc_topics.parquet       → model "nmf"
    classical/lsa_doc_topics.parquet       → model "lsa"
    cooccurrence/community_summary.json    → model "cooccurrence"
  Adding a new model in a future part requires only producing outputs in the
  correct location — no change to this file.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from litsynth.evaluation.coherence import CoherenceEvaluator, CoherenceResult
from litsynth.evaluation.diversity import DiversityEvaluator, DiversityResult
from litsynth.evaluation.interpretability import InterpretabilityEvaluator, InterpretabilityResult
from litsynth.evaluation.stability import StabilityEvaluator, StabilityResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ModelDescriptor:
    """Metadata for one discovered topic model."""
    name: str                     # "bertopic" | "lda" | "nmf" | "lsa" | "cooccurrence"
    doc_topics_path: Path | None  # path to doc_topics.parquet (None for cooccurrence)
    topic_words_path: Path        # path to topic_words JSON
    n_topics: int
    track: str                    # "cooccurrence" | "bertopic" | "classical" | "llm"
    is_deterministic: bool        # True if single-run model (no seed variation)


@dataclass
class ModelEvaluation:
    """All evaluation results for one model."""
    descriptor: ModelDescriptor
    coherence: dict[str, CoherenceResult]   # {metric: result}
    stability: StabilityResult
    diversity: DiversityResult
    interpretability: InterpretabilityResult
    composite_score: float


@dataclass
class ComparisonReport:
    """Definitive comparison across all models."""
    models: list[ModelEvaluation]
    primary_metric: str
    ranked_models: list[str]          # model names sorted by composite_score desc
    best_model: str
    comparison_table: pd.DataFrame    # one row per model, all metrics
    recommendation: str               # programmatically generated narrative


@dataclass
class ComparisonConfig:
    """Validated subset of config/evaluation.yaml → comparison section."""
    primary_metric: str
    rank_ascending: bool
    highlight_threshold: float
    weight_coherence: float
    weight_stability: float
    weight_diversity: float
    weight_human: float

    @classmethod
    def from_yaml(cls, config_path: Path) -> ComparisonConfig:
        with config_path.open() as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        cmp = raw.get("comparison", {})
        return cls(
            primary_metric=cmp.get("primary_metric", "c_v"),
            rank_ascending=cmp.get("rank_ascending", False),
            highlight_threshold=cmp.get("highlight_threshold", 0.5),
            weight_coherence=cmp.get("weight_coherence", 0.40),
            weight_stability=cmp.get("weight_stability", 0.25),
            weight_diversity=cmp.get("weight_diversity", 0.25),
            weight_human=cmp.get("weight_human", 0.10),
        )


# ---------------------------------------------------------------------------
# Main comparator
# ---------------------------------------------------------------------------

class ModelComparator:
    """Aggregate all evaluators and produce the definitive comparison report."""

    def __init__(
        self,
        config_path: Path,
        run_id: str,
        outputs_base: Path,
        processed_dir: Path,
    ) -> None:
        self.config_path = config_path
        self.run_id = run_id
        self.run_dir = outputs_base / run_id
        self.eval_dir = self.run_dir / "evaluation"
        self.cfg = ComparisonConfig.from_yaml(config_path)

        self.coherence_eval = CoherenceEvaluator(config_path, run_id, outputs_base, processed_dir)
        self.stability_eval = StabilityEvaluator(config_path, run_id, outputs_base)
        self.diversity_eval = DiversityEvaluator(config_path)
        self.interp_eval = InterpretabilityEvaluator(config_path, run_id, outputs_base)

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def discover_models(self) -> list[ModelDescriptor]:
        """Scan run_dir for all known model output patterns.

        Returns:
            List of ModelDescriptor, one per discovered model.
        """
        discovered: list[ModelDescriptor] = []

        # BERTopic
        bt_topics = self.run_dir / "bertopic" / "topic_keywords.json"
        bt_doc = self.run_dir / "bertopic" / "doc_topics.parquet"
        if bt_topics.exists():
            n = self._count_topics_bertopic(bt_topics)
            discovered.append(ModelDescriptor(
                name="bertopic",
                doc_topics_path=bt_doc if bt_doc.exists() else None,
                topic_words_path=bt_topics,
                n_topics=n,
                track="bertopic",
                is_deterministic=True,
            ))
            log.info("Discovered: bertopic (%d topics)", n)

        # Classical: LDA, NMF, LSA
        for method in ("lda", "nmf", "lsa"):
            words_path = self.run_dir / "classical" / f"{method}_topic_words.json"
            doc_path = self.run_dir / "classical" / f"{method}_doc_topics.parquet"
            if words_path.exists():
                n = self._count_topics_classical(words_path)
                discovered.append(ModelDescriptor(
                    name=method,
                    doc_topics_path=doc_path if doc_path.exists() else None,
                    topic_words_path=words_path,
                    n_topics=n,
                    track="classical",
                    is_deterministic=False,
                ))
                log.info("Discovered: %s (%d topics)", method, n)

        # Co-occurrence
        cooc_path = self.run_dir / "cooccurrence" / "community_summary.json"
        if cooc_path.exists():
            n = self._count_topics_cooccurrence(cooc_path)
            discovered.append(ModelDescriptor(
                name="cooccurrence",
                doc_topics_path=None,   # connectivity_table.parquet, not doc_topics
                topic_words_path=cooc_path,
                n_topics=n,
                track="cooccurrence",
                is_deterministic=True,
            ))
            log.info("Discovered: cooccurrence (%d communities)", n)

        log.info("Total models discovered: %d", len(discovered))
        return discovered

    # ------------------------------------------------------------------
    # Evaluation runner
    # ------------------------------------------------------------------

    def run_all(
        self,
        models: list[ModelDescriptor] | None = None,
    ) -> ComparisonReport:
        """Run all evaluators for all models and produce ComparisonReport.

        Args:
            models: Pre-populated model list, or None to call discover_models().

        Returns:
            ComparisonReport with full ranking and recommendation.
        """
        if models is None:
            models = self.discover_models()

        if not models:
            raise ValueError(
                f"No models discovered in {self.run_dir}. "
                "Run Parts 3A–3C first to produce topic model outputs."
            )

        evaluations: list[ModelEvaluation] = []
        for desc in models:
            log.info("Evaluating model: %s", desc.name)
            ev = self._evaluate_one(desc)
            evaluations.append(ev)

        report = self._build_report(evaluations)
        self._save_all(report)
        return report

    # ------------------------------------------------------------------
    # Private: evaluate one model
    # ------------------------------------------------------------------

    def _evaluate_one(self, desc: ModelDescriptor) -> ModelEvaluation:
        """Run all evaluators for a single model descriptor."""
        # Load topic words
        topic_words = self.coherence_eval.load_topic_words(desc.name)

        # Coherence (all configured metrics)
        coherence = self.coherence_eval.compute_all_metrics(desc.name, topic_words)

        # Stability (from grid CSV or deterministic)
        seed_scores = self.stability_eval.load_seed_scores(desc.name)
        if not seed_scores and not desc.is_deterministic:
            # Use primary metric coherence score as single-seed fallback
            primary = coherence.get(self.cfg.primary_metric)
            seed_scores = [primary.score] if primary else []
        stability = self.stability_eval.compute(desc.name, seed_scores)

        # Diversity
        diversity = self.diversity_eval.compute(desc.name, topic_words)

        # Interpretability (loads existing ratings if present)
        interpretability = self.interp_eval.compute_summary(desc.name)

        # Composite score
        composite = self._composite_score(coherence, stability, diversity, interpretability)

        return ModelEvaluation(
            descriptor=desc,
            coherence=coherence,
            stability=stability,
            diversity=diversity,
            interpretability=interpretability,
            composite_score=round(composite, 6),
        )

    def _composite_score(
        self,
        coherence: dict[str, CoherenceResult],
        stability: StabilityResult,
        diversity: DiversityResult,
        interpretability: InterpretabilityResult,
    ) -> float:
        """Compute weighted composite score.

        Formula (see module docstring for full rationale):
          composite = w_coh × coh + w_stab × (1−CV) + w_div × jaccard + w_human × human

        CV is clamped to [0,1] before inversion so the stability term is always
        non-negative. When pairwise_jaccard_diversity is None (single-topic
        model), the diversity weight is dropped and the remaining weights are
        renormalized.
        """
        import math

        # Coherence term: primary metric score (normalised to [0,1])
        primary_result = coherence.get(self.cfg.primary_metric)
        if primary_result and not math.isnan(primary_result.score):
            coh_score = max(0.0, min(1.0, primary_result.score))
        else:
            coh_score = 0.0

        # Stability term: 1 − CV (CV clamped to [0,1])
        stab_score = max(0.0, min(1.0, 1.0 - stability.cv))

        # Diversity term: pairwise Jaccard diversity (already in [0,1])
        jd = diversity.pairwise_jaccard_diversity
        if jd is None:
            # Single-topic model — renormalize weights without diversity
            total_w = self.cfg.weight_coherence + self.cfg.weight_stability + self.cfg.weight_human
            w_coh = self.cfg.weight_coherence / total_w if total_w > 0 else 0
            w_stab = self.cfg.weight_stability / total_w if total_w > 0 else 0
            w_div = 0.0
            w_human = self.cfg.weight_human / total_w if total_w > 0 else 0
            div_score = 0.0
        else:
            w_coh = self.cfg.weight_coherence
            w_stab = self.cfg.weight_stability
            w_div = self.cfg.weight_diversity
            w_human = self.cfg.weight_human
            div_score = max(0.0, min(1.0, jd))

        # Human ratings term (0.0 if no ratings — weights NOT renormalized)
        if interpretability.has_human_ratings:
            human_score = interpretability.mean_coherence_rating / 5.0
        else:
            human_score = 0.0
            w_human = 0.0  # already zero unless ratings exist

        composite = (
            w_coh * coh_score
            + w_stab * stab_score
            + w_div * div_score
            + w_human * human_score
        )
        return composite

    # ------------------------------------------------------------------
    # Private: build report
    # ------------------------------------------------------------------

    def _build_report(self, evaluations: list[ModelEvaluation]) -> ComparisonReport:
        """Assemble ComparisonReport from list of ModelEvaluation."""
        import math

        # Sort by composite score descending
        ranked = sorted(evaluations, key=lambda e: e.composite_score, reverse=True)
        ranked_names = [e.descriptor.name for e in ranked]
        best = ranked[0].descriptor.name

        # Build comparison table
        rows = []
        for rank, ev in enumerate(ranked, start=1):
            primary_coh = ev.coherence.get(self.cfg.primary_metric)
            c_v = primary_coh.score if primary_coh else float("nan")
            c_npmi_res = ev.coherence.get("c_npmi")
            c_npmi = c_npmi_res.score if c_npmi_res else float("nan")
            u_mass_res = ev.coherence.get("u_mass")
            u_mass = u_mass_res.score if u_mass_res else float("nan")

            rows.append({
                "rank": rank,
                "model": ev.descriptor.name,
                "track": ev.descriptor.track,
                "n_topics": ev.descriptor.n_topics,
                "c_v": round(c_v, 4) if not math.isnan(c_v) else None,
                "c_npmi": round(c_npmi, 4) if not math.isnan(c_npmi) else None,
                "u_mass": round(u_mass, 4) if not math.isnan(u_mass) else None,
                "stability_cv": round(ev.stability.cv, 4),
                "is_deterministic": ev.stability.is_deterministic,
                "jaccard_diversity": round(ev.diversity.pairwise_jaccard_diversity, 4)
                    if ev.diversity.pairwise_jaccard_diversity is not None else None,
                "unique_words_pct": round(ev.diversity.proportion_unique_words * 100, 1),
                "has_human_ratings": ev.interpretability.has_human_ratings,
                "composite_score": round(ev.composite_score, 4),
            })
        comparison_table = pd.DataFrame(rows)

        recommendation = self._generate_recommendation(ranked)

        return ComparisonReport(
            models=evaluations,
            primary_metric=self.cfg.primary_metric,
            ranked_models=ranked_names,
            best_model=best,
            comparison_table=comparison_table,
            recommendation=recommendation,
        )

    def _generate_recommendation(
        self,
        ranked: list[ModelEvaluation],
    ) -> str:
        """Generate a programmatic recommendation narrative."""
        import math

        n = len(ranked)
        best = ranked[0]
        best_name = best.descriptor.name.upper()
        best_score = best.composite_score

        # Identify primary strength
        primary_coh = best.coherence.get(self.cfg.primary_metric)
        coh_val = primary_coh.score if primary_coh and not math.isnan(primary_coh.score) else 0.0
        stab_val = 1.0 - best.stability.cv
        div_val = best.diversity.pairwise_jaccard_diversity or 0.0

        strengths = sorted(
            [("coherence", coh_val), ("stability", stab_val), ("diversity", div_val)],
            key=lambda x: x[1], reverse=True,
        )
        primary_strength = strengths[0][0]

        second_str = ""
        if n >= 2:
            second = ranked[1]
            second_str = (
                f"{second.descriptor.name.upper()} is the strongest alternative "
                f"(composite={second.composite_score:.3f}). "
            )

        bertopic_note = ""
        if best_name != "BERTOPIC":
            bt_ev = next((e for e in ranked if e.descriptor.name == "bertopic"), None)
            if bt_ev:
                bt_coh = bt_ev.coherence.get(self.cfg.primary_metric)
                bt_val = bt_coh.score if bt_coh else 0.0
                bertopic_note = (
                    f"Note: BERTopic's semantic embedding approach may still be preferred "
                    f"for interpretability despite lower {self.cfg.primary_metric} "
                    f"({bt_val:.3f}) — its topics capture meaning beyond vocabulary overlap. "
                )

        # Recommend model for temporal analysis
        temporal_rec = best.descriptor.name
        rec = (
            f"Based on {n} models evaluated, {best_name} achieves the highest "
            f"composite score ({best_score:.3f}) driven by {primary_strength}. "
            f"{second_str}"
            f"{bertopic_note}"
            f"For the temporal analysis in Part 4, {temporal_rec} topics are "
            f"recommended as the primary representation."
        )
        return rec

    # ------------------------------------------------------------------
    # Private: save all outputs
    # ------------------------------------------------------------------

    def _save_all(self, report: ComparisonReport) -> None:
        """Write all evaluation artifacts to data/outputs/{run_id}/evaluation/."""
        import math

        coh_dir = self.eval_dir / "coherence"
        stab_dir = self.eval_dir / "stability"
        div_dir = self.eval_dir / "diversity"
        interp_dir = self.eval_dir / "interpretability"
        cmp_dir = self.eval_dir / "comparison"
        for d in (coh_dir, stab_dir, div_dir, interp_dir, cmp_dir):
            d.mkdir(parents=True, exist_ok=True)

        # --- Coherence ---
        coh_summary_rows = []
        for ev in report.models:
            for metric, res in ev.coherence.items():
                coh_summary_rows.append({
                    "model": ev.descriptor.name,
                    "metric": metric,
                    "score": round(res.score, 6) if not math.isnan(res.score) else None,
                    "n_topics": res.n_topics_evaluated,
                })
                coh_path = coh_dir / f"{ev.descriptor.name}_{metric}_coherence.json"
                coh_path.write_text(json.dumps({
                    "model_name": res.model_name,
                    "metric": res.metric,
                    "score": res.score if not math.isnan(res.score) else None,
                    "per_topic_scores": {str(k): v for k, v in res.per_topic_scores.items()},
                    "n_topics_evaluated": res.n_topics_evaluated,
                    "topn_used": res.topn_used,
                }, indent=2))
        pd.DataFrame(coh_summary_rows).to_csv(coh_dir / "coherence_summary.csv", index=False)

        # --- Stability ---
        stab_rows = []
        for ev in report.models:
            sr = ev.stability
            stab_path = stab_dir / f"{ev.descriptor.name}_stability.json"
            stab_path.write_text(json.dumps({
                "model_name": sr.model_name,
                "coherence_scores": sr.coherence_scores,
                "mean": sr.mean,
                "std": sr.std,
                "cv": sr.cv,
                "n_seeds": sr.n_seeds,
                "is_deterministic": sr.is_deterministic,
            }, indent=2))
            stab_rows.append({
                "model": sr.model_name, "mean": sr.mean, "std": sr.std,
                "cv": sr.cv, "n_seeds": sr.n_seeds,
                "is_deterministic": sr.is_deterministic,
            })
        pd.DataFrame(stab_rows).to_csv(stab_dir / "stability_summary.csv", index=False)

        # --- Diversity ---
        div_rows = []
        for ev in report.models:
            dr = ev.diversity
            div_path = div_dir / f"{ev.descriptor.name}_diversity.json"
            div_path.write_text(json.dumps({
                "model_name": dr.model_name,
                "pairwise_jaccard_diversity": dr.pairwise_jaccard_diversity,
                "proportion_unique_words": dr.proportion_unique_words,
                "n_topics": dr.n_topics,
                "topn_used": dr.topn_used,
            }, indent=2))
            div_rows.append({
                "model": dr.model_name,
                "pairwise_jaccard_diversity": dr.pairwise_jaccard_diversity,
                "proportion_unique_words": dr.proportion_unique_words,
                "n_topics": dr.n_topics,
            })
        pd.DataFrame(div_rows).to_csv(div_dir / "diversity_summary.csv", index=False)

        # --- Interpretability ---
        interp_rows = []
        for ev in report.models:
            ir = ev.interpretability
            interp_rows.append({
                "model": ir.model_name,
                "mean_coherence_rating": ir.mean_coherence_rating,
                "mean_interpretability_rating": ir.mean_interpretability_rating,
                "n_topics_rated": ir.n_topics_rated,
                "has_human_ratings": ir.has_human_ratings,
            })
        pd.DataFrame(interp_rows).to_csv(
            interp_dir / "interpretability_summary.csv", index=False
        )

        # --- Comparison ---
        report.comparison_table.to_csv(cmp_dir / "comparison_table.csv", index=False)
        try:
            report.comparison_table.to_excel(
                cmp_dir / "comparison_table.xlsx", index=False
            )
        except Exception as exc:
            log.warning("Excel export failed (openpyxl?): %s", exc)

        cmp_report_path = cmp_dir / "comparison_report.json"
        cmp_report_path.write_text(json.dumps({
            "primary_metric": report.primary_metric,
            "best_model": report.best_model,
            "ranked_models": report.ranked_models,
            "recommendation": report.recommendation,
        }, indent=2))

        rec_path = cmp_dir / "recommendation.txt"
        rec_path.write_text(report.recommendation)

        log.info("Evaluation outputs saved to %s", self.eval_dir)

    # ------------------------------------------------------------------
    # Private: topic count helpers
    # ------------------------------------------------------------------

    def _count_topics_bertopic(self, path: Path) -> int:
        raw = json.loads(path.read_text())
        return sum(1 for k in raw if int(k) != -1)

    def _count_topics_classical(self, path: Path) -> int:
        raw = json.loads(path.read_text())
        return len(raw)

    def _count_topics_cooccurrence(self, path: Path) -> int:
        raw = json.loads(path.read_text())
        return len(raw)
