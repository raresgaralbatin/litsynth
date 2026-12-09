"""Generic full-pipeline runner.

Runs the same five-part workflow against any (config, dataset) pair:
  Part 1  — Ingestion          (WoS adapter → canonical Paper)
  Part 2  — Preprocessing      (spaCy + gensim Phrases)
  Part 3a — Co-occurrence      (Track A: Leximancer replica)
  Part 3c — Classical models   (Track C: LSA + LDA + NMF)
  Part 3b — BERTopic           (Track B: SPECTER → UMAP → HDBSCAN → c-TF-IDF)
  Part 4  — Temporal analysis  (Wilden Appendix A5 connectivity tables)
  Part 5  — Evaluation         (cross-model coherence/diversity ranking)

All outputs live under data/outputs/{run_id}/, where
    run_id = sha256(config_yaml_bytes + source_file_bytes)[:12]

Usage:
    python scripts/run_pipeline.py --dataset flow
    python scripts/run_pipeline.py --dataset wilden
    python scripts/run_pipeline.py --config config/base.yaml --data data/raw/wos.xls
    python scripts/run_pipeline.py --dataset flow --skip-bertopic
    python scripts/run_pipeline.py --dataset wilden --only-fast
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import yaml
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")


DATASET_PRESETS = {
    "flow": {
        "config": project_root / "config" / "base.yaml",
        "data": project_root / "data" / "raw" / "wos.xls",
        "source_config": project_root / "config" / "sources" / "wos.yaml",
        "label": "FLOW (Csikszentmihalyi 1975)",
        "loader": "wos",
        # BERTopic tuned on flow corpus (477 abstracts):
        # scripts/tune_bertopic.py --dataset flow → best composite score
        "bertopic_override": None,  # yaml defaults apply (min_cluster_size=15, n_neighbors=20, min_samples=5)
    },
    "wilden": {
        # Full Wilden corpus in the team's WoS plain-text export format.
        "config": project_root / "config" / "wilden_base.yaml",
        "data": project_root / "data" / "raw" / "wilden_source_enhanced",
        "source_config": project_root / "config" / "sources" / "wos.yaml",
        "label": "WILDEN (March 1991) replication",
        "loader": "wos",
        # BERTopic tuned on wilden corpus (4,796 abstracts) — extended grid:
        # scripts/tune_bertopic.py --dataset wilden --grid extended
        "bertopic_override": {"min_cluster_size": 50, "min_samples": 5, "n_neighbors": 30},
    },
    "csikszentmihalyi": {
        # Curated Scopus export. Started from 7,331 papers; filtered to 1,862 by
        # scripts/curate_csikszentmihalyi.py per supervisor's criteria:
        #   (a) paper must cite at least one work by Mihaly Csikszentmihalyi
        #   (b) paper must be in a journal from FT50 ∪ ABS≥3 ∪ VHB≥B ∪ ScopusQ1-Marketing
        # See data/curation/curation_summary.json for full breakdown.
        "config": project_root / "config" / "base.yaml",
        "data": project_root / "data" / "raw" / "csikszentmihalyi_source_enhanced"
                / "csikszentmihalyi_curated.csv",
        "source_config": project_root / "config" / "sources" / "scopus.yaml",
        "label": "CSIKSZENTMIHALYI (1975) — curated (FT50/ABS3/VHB-B/Scopus-Q1)",
        "loader": "scopus",
        # BERTopic params re-tuned on the curated 1,860-paper corpus —
        # standard grid winner (see data/tuning/bertopic_tuning_*.md).
        "bertopic_override": {"min_cluster_size": 20, "min_samples": 5, "n_neighbors": 20},
    },
    "csikszentmihalyi_v2": {
        # Corrected corpus (2026-09-03), produced by scripts/curate_csikszentmihalyi.py:
        #   + drops the 26 records whose abstract is the Scopus placeholder
        #     "[No abstract available]"
        #   + drops ~11 near-duplicate records (same title + first author,
        #     year ±1; legacy JSTOR vs publisher DOI, case-differing DOI,
        #     DOI-less re-index), keeping the higher-cited record
        #   + sorted by the canonical citation-rank spec so row number == paper_id
        # The v1 preset above is kept untouched so run fed396d79c96 stays
        # addressable for the before/after comparison (scripts/compare_runs.py).
        "config": project_root / "config" / "base.yaml",
        "data": project_root / "data" / "raw" / "csikszentmihalyi_source_enhanced"
                / "csikszentmihalyi_curated_v2.csv",
        "source_config": project_root / "config" / "sources" / "scopus.yaml",
        "label": "CSIKSZENTMIHALYI (1975) — curated v2 (placeholder abstracts + near-duplicates removed)",
        "loader": "scopus",
        # Same tuned BERTopic parameters as v1 — the corpus change is small
        # (−37 of 1,860 papers) and the comparison must hold the model fixed.
        "bertopic_override": {"min_cluster_size": 20, "min_samples": 5, "n_neighbors": 20},
    },
    "csikszentmihalyi_v3": {
        # v2 + abstract recovery (2026-09-08), produced by scripts/curate_csikszentmihalyi.py:
        #   the 26 records Scopus exported without an abstract were looked up by
        #   hand (publisher page, Crossref, OpenAlex, author upload); the 14 with
        #   a real abstract are put back, the 12 without stay dropped. Audit
        #   trail: data/curation/no_abstract_recovery.csv. The curated CSV gains
        #   one column, "Abstract source", so provenance travels with the data.
        # v1 and v2 presets are kept so runs fed396d79c96 and 5c6bc7b0990f
        # stay addressable for scripts/compare_runs.py.
        "config": project_root / "config" / "base.yaml",
        "data": project_root / "data" / "raw" / "csikszentmihalyi_source_enhanced"
                / "csikszentmihalyi_curated_v3.csv",
        "source_config": project_root / "config" / "sources" / "scopus.yaml",
        "label": "CSIKSZENTMIHALYI (1975) — curated v3 (v2 + 14 recovered abstracts)",
        "loader": "scopus",
        # Model held fixed across v1 → v2 → v3 so every difference is the corpus.
        "bertopic_override": {"min_cluster_size": 20, "min_samples": 5, "n_neighbors": 20},
    },
    "csikszentmihalyi_v4": {
        # Curation audit (2026-09-08): the v1–v3 citation regex missed >50
        # misspellings of the surname and had wrongly excluded 358 citing
        # records (83 in allowlisted journals); the near-duplicate key missed
        # two pairs. Both rules corrected in scripts/curate_csikszentmihalyi.py;
        # two more placeholder abstracts recovered. FT50 list unchanged (as
        # supplied by the supervisor). v1–v3 presets kept for compare_runs.py.
        "config": project_root / "config" / "base.yaml",
        "data": project_root / "data" / "raw" / "csikszentmihalyi_source_enhanced"
                / "csikszentmihalyi_curated_v4.csv",
        "source_config": project_root / "config" / "sources" / "scopus.yaml",
        "label": "CSIKSZENTMIHALYI (1975) — curated v4 (corrected citation check + dedup)",
        "loader": "scopus",
        # 2026-09-09: no override any more — the final BERTopic parameters
        # (n_neighbors=50, min_cluster_size=20) live in config/models/bertopic.yaml,
        # where the run identifier sees them. Earlier v4 runs (ad64e2c8fa1a,
        # 25825d3c4a6b, 45b2eb8f2142) used the in-code override nn=20/mc=20.
        "bertopic_override": None,
    },
    "wilden_scopus": {
        # Wilden (2018) replication corpus rebuilt from Scopus (2026-09-08 export,
        # curated by scripts/curate_wilden.py). Same preprocessing as base.yaml;
        # its own models directory (config/models_wilden) carries the BERTopic
        # parameters tuned for a ~4,700-abstract corpus (n_neighbors=30, mcs=50).
        "config": project_root / "config" / "wilden_scopus.yaml",
        "data": project_root / "data" / "raw" / "wilden_scopus_curated"
                / "wilden_scopus_curated.csv",
        "source_config": project_root / "config" / "sources" / "scopus.yaml",
        "label": "WILDEN (March 1991) replication — Scopus secondary-document export, curated",
        "loader": "scopus",
        "bertopic_override": None,
    },
}
COOC_CONFIG_PATH = project_root / "config" / "models" / "cooccurrence.yaml"
CLASSICAL_CONFIG_PATH = project_root / "config" / "models" / "classical.yaml"
BERTOPIC_CONFIG_PATH = project_root / "config" / "models" / "bertopic.yaml"
EVAL_CONFIG_PATH = project_root / "config" / "evaluation.yaml"


def _model_config_path(settings, name: str):
    """Model YAML resolved from the base config's ``paths.model_configs`` (the
    directory that the run identifier hashes), so each corpus can carry its own
    model parameters; falls back to config/models/ for configs without the key."""
    d = project_root / settings.paths.model_configs
    return d / name if d.is_dir() else project_root / "config" / "models" / name
TEMPORAL_CONFIG_PATH = project_root / "config" / "temporal.yaml"


def main(
    config_path: Path,
    data_path: Path,
    label: str,
    source_config_path: Path | None = None,
    loader_type: str = "wos",
    bertopic_override: dict | None = None,
    skip_bertopic: bool = False,
    only_fast: bool = False,
) -> None:
    t_total = time.time()
    log.info("=" * 70)
    log.info("PIPELINE: %s", label)
    log.info("Dataset: %s", data_path)
    log.info("Config:  %s", config_path)
    log.info("=" * 70)

    # -------------------------------------------------------------------
    # Part 1: Ingestion
    # -------------------------------------------------------------------
    log.info("\n[PART 1] Ingestion")
    t0 = time.time()
    from src.config import get_settings, load_source_config

    settings = get_settings(config_path)
    effective_source_cfg_path = (
        source_config_path
        if source_config_path is not None
        else project_root / "config" / "sources" / "wos.yaml"
    )
    source_config = load_source_config(effective_source_cfg_path)

    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(source_config, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(source_config, settings)

    run_id = loader.compute_run_id(data_path, effective_source_cfg_path)
    papers = loader.load(data_path)

    log.info("run_id:        %s", run_id)
    log.info("Papers:        %d", len(papers))
    from src.preprocessing.pipeline import has_abstract
    log.info("With abstract: %d", sum(1 for p in papers if has_abstract(p)))
    # Guard against fully-missing year metadata — crashes the pipeline
    # before any analysis if we naively call min()/max() on empty generators.
    years = [p.year for p in papers if p.year is not None]
    if years:
        log.info("Year range:    %d - %d", min(years), max(years))
    else:
        log.warning("Year range:    (no papers have a year value)")
    log.info("Part 1 done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Part 2: Preprocessing
    # -------------------------------------------------------------------
    log.info("\n[PART 2] Preprocessing")
    t0 = time.time()
    from src.preprocessing.pipeline import Preprocessor
    from src.ingestion.base import ProcessedCorpus

    processed_dir = project_root / settings.paths.data_processed
    preprocessor = Preprocessor(settings)

    if ProcessedCorpus.cache_exists(run_id, processed_dir):
        log.info("Cache hit — loading ProcessedCorpus from disk")
        corpus = ProcessedCorpus.load(run_id, processed_dir)
    else:
        corpus = preprocessor.process(
            papers,
            run_id=run_id,
            input_path=data_path,
            config_path=config_path,
        )

    n_docs = len(corpus.tokenized_docs)
    log.info("Vocab size:   %d", len(corpus.vocab))
    log.info("Documents:    %d", n_docs)
    log.info("Total tokens: %d", sum(len(t) for t in corpus.tokenized_docs.values()))
    log.info("Part 2 done in %.1fs", time.time() - t0)

    output_base = project_root / settings.paths.data_outputs / run_id
    output_base.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------
    # Part 3a: Co-occurrence (Track A — Leximancer replica)
    # -------------------------------------------------------------------
    log.info("\n[PART 3a] Co-occurrence analysis (Track A)")
    t0 = time.time()
    from src.text_mining.cooccurrence import (
        ConceptExtractor, ConceptClustering, save_outputs as save_cooc,
    )

    with _model_config_path(settings, "cooccurrence.yaml").open() as f:
        cooc_config = yaml.safe_load(f)

    # No corpus-size override here — cooccurrence.yaml uses corpus-proportional
    # floors (min_concept_freq_pct, min_edge_weight_pct) so the effective
    # frequency thresholds scale automatically with n_docs. See cooccurrence.py
    # extract() for the resolution logic.

    cooc_dir = output_base / "cooccurrence"
    if (cooc_dir / "community_summary.json").exists():
        log.info("  [resume] cooccurrence artefacts already present — skipping")
    else:
        extractor = ConceptExtractor(cooc_config, settings)
        graph = extractor.extract(corpus)
        log.info("Graph: %d nodes, %d edges",
                 graph.number_of_nodes(), graph.number_of_edges())

        clustering = ConceptClustering(cooc_config, settings)
        cooc_result = clustering.cluster(graph, corpus, run_id, cooc_dir)
        save_cooc(cooc_result)
        log.info("Communities: %d", len(cooc_result.community_summaries))

        # community_table.{md,csv,html} + community_year_activity.html are
        # now produced inline by CooccurrenceResult.save_outputs() via
        # src.text_mining.community_tables — no separate driver hook
        # needed (this used to subprocess-call scripts/cooccurrence_tables.py).
    log.info("Part 3a done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Part 3c: Classical models (Track C — LSA, LDA, NMF)
    # -------------------------------------------------------------------
    log.info("\n[PART 3c] Classical topic modeling (Track C)")
    t0 = time.time()
    from src.text_mining.classical import (
        ClassicalTopicModel, save_classical_outputs,
    )

    with _model_config_path(settings, "classical.yaml").open() as f:
        classical_config = yaml.safe_load(f)

    classical_dir = output_base / "classical"
    # NMF is the production deterministic anchor and ALWAYS runs, so its
    # artefacts are the right resume sentinel. LDA/LSA may or may not be
    # present depending on whether the run was in --research-classical mode.
    if (classical_dir / "nmf_topic_words.json").exists():
        log.info("  [resume] classical artefacts already present — skipping")
    else:
        # config/models/classical.yaml::enabled_methods controls which methods
        # run by default. --research-classical forces all three.
        configured = list(classical_config.get("enabled_methods", ["nmf"]))
        if getattr(args, "research_classical", False):
            log.info("  --research-classical: forcing LSA + LDA + NMF")
            configured = ["lsa", "lda", "nmf"]
        if "nmf" not in configured:
            configured.append("nmf")  # production anchor — non-negotiable
        log.info("  Classical methods enabled: %s", configured)

        ctm = ClassicalTopicModel(classical_config, settings)
        tfidf = ctm.build_tfidf(corpus)
        log.info("TF-IDF: %s, sparsity=%.1f%%",
                 tfidf.matrix.shape,
                 100 * (1 - tfidf.matrix.nnz
                        / (tfidf.matrix.shape[0] * tfidf.matrix.shape[1])))

        lsa_result = None
        if "lsa" in configured:
            log.info("  Fitting LSA ...")
            lsa_result = ctm.fit_lsa(tfidf, corpus)
            log.info("  LSA: %d topics, coherence=%.4f",
                     lsa_result.n_topics, lsa_result.optimal_coherence_mean)

        log.info("  Fitting NMF (production anchor) ...")
        nmf_result = ctm.fit_nmf(tfidf, corpus)
        log.info("  NMF: %d topics, coherence=%.4f",
                 nmf_result.n_topics, nmf_result.optimal_coherence_mean)

        lda_result = None
        if "lda" in configured:
            log.info("  Fitting LDA (slow — may take 10-30 min for large corpora) ...")
            lda_result = ctm.fit_lda(tfidf, corpus)
            log.info("  LDA: %d topics, coherence=%.4f",
                     lda_result.n_topics, lda_result.optimal_coherence_mean)

        save_classical_outputs(
            nmf_result, tfidf,
            lda=lda_result,
            lsa=lsa_result,
            output_dir=classical_dir,
        )
        from src.visualization.topic_plots import save_classical_plots
        save_classical_plots(
            nmf_result,
            lda=lda_result,
            lsa=lsa_result,
            output_dir=classical_dir,
        )
    log.info("Part 3c done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Part 3b: BERTopic (Track B — neural topic modeling)
    # -------------------------------------------------------------------
    if not skip_bertopic and not only_fast:
        log.info("\n[PART 3b] BERTopic (Track B — may take 10-20 min for embeddings)")
        t0 = time.time()
        from src.text_mining.bertopic_model import (
            BERTopicModel, save_outputs as save_bt,
        )

        with _model_config_path(settings, "bertopic.yaml").open() as f:
            bt_config = yaml.safe_load(f)

        # Apply per-dataset BERTopic overrides when provided. These are chosen
        # by the empirical grid-search tuner (scripts/tune_bertopic.py) and
        # documented in data/tuning/bertopic_tuning_*.md. Using per-dataset
        # overrides rather than corpus-size heuristics is more robust — corpus
        # structure (breadth, vocabulary diversity) matters as much as size.
        if bertopic_override:
            bt_config["hdbscan"]["min_cluster_size"] = bertopic_override["min_cluster_size"]
            bt_config["hdbscan"]["min_samples"]      = bertopic_override["min_samples"]
            bt_config["umap"]["n_neighbors"]         = bertopic_override["n_neighbors"]
            log.info(
                "  [override] BERTopic: min_cluster_size=%d, n_neighbors=%d, "
                "min_samples=%d (per-dataset tuning)",
                bertopic_override["min_cluster_size"],
                bertopic_override["n_neighbors"],
                bertopic_override["min_samples"],
            )

        bertopic_dir = output_base / "bertopic"
        if (bertopic_dir / "topic_barchart.html").exists():
            log.info("  [resume] bertopic artefacts already present — skipping")
        else:
            bt_model = BERTopicModel(bt_config, settings)
            bt_result = bt_model.fit(corpus, run_id, bertopic_dir)
            save_bt(bt_result)
            from src.visualization.topic_plots import save_topic_plots
            save_topic_plots(bt_result, corpus)
            n_topics = len([t for t in bt_result.topic_keywords if t != -1])
            n_outliers = int(bt_result.doc_topics["is_outlier"].sum())
            log.info("BERTopic: %d topics, %d outliers", n_topics, n_outliers)
        log.info("Part 3b done in %.1fs", time.time() - t0)
    else:
        log.info("\n[PART 3b] BERTopic — SKIPPED (--skip-bertopic or --only-fast)")

    # -------------------------------------------------------------------
    # Part 4: Temporal analysis (minimal — viz/ + llm_temporal/ + metadata.json)
    # -------------------------------------------------------------------
    # Delegates to scripts/run_temporal.py, which produces exactly the
    # supervisor-facing artefacts: theme_streamgraph.html + per-track
    # trends_<track>.html under temporal/viz/, the LLM-aggregated category
    # tables under temporal/llm_temporal/, and temporal_run_metadata.json.
    # Skipped when bertopic is absent (streamgraph + dynamic-bertopic both
    # depend on doc_topics.parquet from Track B).
    bt_keywords = output_base / "bertopic" / "topic_keywords.json"
    if bt_keywords.exists():
        log.info("\n[PART 4] Temporal analysis")
        t0 = time.time()
        import subprocess
        cmd = [sys.executable, str(project_root / "scripts" / "run_temporal.py"),
               "--run-id", run_id]
        # No --skip-llm: if Track D extractions are absent we get a
        # mock-marked llm_temporal/ placeholder folder (manifest.json
        # records is_mock=true), matching the csik run pattern. Track D
        # can be run separately later and the placeholder gets replaced.
        try:
            subprocess.run(cmd, check=True, cwd=project_root)
            log.info("Part 4 done in %.1fs", time.time() - t0)
        except subprocess.CalledProcessError as exc:
            log.warning("temporal analysis failed: %s (continuing)", exc)
    else:
        log.info("\n[PART 4] Temporal — SKIPPED (no bertopic outputs)")

    # -------------------------------------------------------------------
    # Part 5: Diachronic concept drift (year-windowed PPMI + LLM narrative)
    # -------------------------------------------------------------------
    # Delegates to scripts/run_diachronic.py, which writes the minimal
    # supervisor-facing artefacts under diachronic/. Skipped when the cooc
    # track is absent (we need its vocab as the shared feature space).
    cooc_summary = output_base / "cooccurrence" / "community_summary.json"
    if cooc_summary.exists() and args.dataset:
        log.info("\n[PART 5] Diachronic drift")
        t0 = time.time()
        import subprocess
        cmd = [sys.executable, str(project_root / "scripts" / "run_diachronic.py"),
               "--dataset", args.dataset, "--run-id", run_id]
        try:
            subprocess.run(cmd, check=True, cwd=project_root)
            log.info("Part 5 done in %.1fs", time.time() - t0)
        except subprocess.CalledProcessError as exc:
            log.warning("diachronic drift failed: %s (continuing)", exc)
    else:
        log.info("\n[PART 5] Diachronic — SKIPPED (no cooc output)")

    # -------------------------------------------------------------------
    # Part 6: All-methods paper index (uid × method × topic_id × label)
    # -------------------------------------------------------------------
    # Cross-method join required by the dashboard's paper-detail modal:
    # one row per paper, one column group per topic-modeling method. Saved
    # at <run>/all_methods_papers.{csv,xlsx} plus per-method sidecars in
    # <run>/<method>/papers.csv. Skipped when bertopic is absent (the
    # method joins need at least one method's per-paper assignments to
    # be useful).
    bt_keywords = output_base / "bertopic" / "topic_keywords.json"
    if bt_keywords.exists() and args.dataset:
        log.info("\n[PART 6] All-methods paper index")
        t0 = time.time()
        import subprocess
        cmd = [sys.executable, str(project_root / "scripts" / "build_paper_topic_index.py"),
               "--dataset", args.dataset]
        try:
            subprocess.run(cmd, check=True, cwd=project_root)
            log.info("Part 6 done in %.1fs", time.time() - t0)
        except subprocess.CalledProcessError as exc:
            log.warning("paper index build failed: %s (continuing)", exc)
    else:
        log.info("\n[PART 6] Paper index — SKIPPED (no bertopic output)")

    # Part 6 (legacy cross-track evaluation) was removed from the pipeline
    # on 2026-06-21. ModelComparator remains in src/evaluation/ for ad-hoc
    # analysis; the existing csik comparison data on disk is referenced by
    # the methodology section of the report.

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    log.info("\n" + "=" * 70)
    log.info("PIPELINE COMPLETE: %s", label)
    log.info("run_id:  %s", run_id)
    log.info("Outputs: %s", output_base)
    log.info("Total elapsed: %.1fs", time.time() - t_total)
    log.info("=" * 70)

    years_for_summary = [p.year for p in papers if p.year is not None]
    summary = {
        "run_id": run_id,
        "label": label,
        "dataset": str(data_path),
        "config": str(config_path),
        "n_papers_ingested": len(papers),
        "n_papers_with_abstract": sum(1 for p in papers if p.abstract),
        "year_range": (
            [min(years_for_summary), max(years_for_summary)]
            if years_for_summary else None
        ),
        "vocab_size": len(corpus.vocab),
        "elapsed_seconds": round(time.time() - t_total, 1),
    }
    summary_path = output_base / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Run summary: %s", summary_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Full computational-synthesis pipeline")
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_PRESETS.keys()),
        help="Preset dataset (flow | wilden). Overrides --config and --data.",
    )
    parser.add_argument("--config", type=Path,
                        help="Path to base config YAML (e.g. config/base.yaml)")
    parser.add_argument("--data", type=Path,
                        help="Path to raw WoS export (xls/xlsx)")
    parser.add_argument("--label", type=str, default=None,
                        help="Optional label for log output and run_summary.json")
    parser.add_argument("--skip-bertopic", action="store_true",
                        help="Skip BERTopic (saves ~10-20 min)")
    parser.add_argument("--only-fast", action="store_true",
                        help="Run ingestion + preprocessing + cooccurrence + classical only")
    parser.add_argument("--research-classical", action="store_true",
                        help="Run all three classical methods (LSA + LDA + NMF) instead "
                             "of the production NMF-only default. Adds ~30-40 min on the "
                             "csikszentmihalyi corpus for the multi-method comparison "
                             "table; useful when redoing the report's methodology section.")
    args = parser.parse_args()

    if args.dataset:
        preset = DATASET_PRESETS[args.dataset]
        args.config           = preset["config"]
        args.data             = preset["data"]
        args.source_config    = preset.get("source_config")
        args.loader           = preset.get("loader", "wos")
        args.bertopic_override = preset.get("bertopic_override")
        if args.label is None:
            args.label = preset["label"]
    elif not (args.config and args.data):
        parser.error("Must provide --dataset or both --config and --data.")
    else:
        args.source_config     = None
        args.loader            = "wos"
        args.bertopic_override = None
    if args.label is None:
        args.label = f"{args.config.name} | {args.data.name}"
    return args


if __name__ == "__main__":
    args = parse_args()
    main(
        config_path=args.config,
        data_path=args.data,
        label=args.label,
        source_config_path=getattr(args, "source_config", None),
        loader_type=getattr(args, "loader", "wos"),
        bertopic_override=getattr(args, "bertopic_override", None),
        skip_bertopic=args.skip_bertopic,
        only_fast=args.only_fast,
    )
