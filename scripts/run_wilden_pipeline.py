"""Full pipeline runner for the Wilden (March 1991) replication dataset.

Applies the same filters Wilden et al. (2018) used on the March (1991) corpus:
  - English-language journal articles only
  - Year range 1991-2016
  - Abstracts used for text mining (3,684 in Wilden; ~3,829 in our export)
  - Stop list: Leximancer defaults + academic noise + focal author "march"
  - Excludes name-like concepts via spaCy POS filtering (PROPN excluded)

Runs sequentially:
  Part 1  — Ingestion
  Part 2  — Preprocessing (spaCy + gensim Phrases)
  Part 3a — Co-occurrence (Track A: Leximancer replica)
  Part 3c — Classical models (Track C: LSA, LDA, NMF)
  Part 3b — BERTopic (Track B: neural topic modeling)
  Part 4  — Temporal analysis (Wilden A5 connectivity tables)
  Part 5  — Evaluation (model comparison and ranking)

All outputs are written to data/outputs/{run_id}/ where run_id is the
sha256[:12] of the wilden config + wilden data file bytes.

Usage:
    python scripts/run_wilden_pipeline.py
    python scripts/run_wilden_pipeline.py --skip-bertopic   # skip slow embedding step
    python scripts/run_wilden_pipeline.py --only-fast       # cooccurrence + classical only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import yaml
from pathlib import Path

# ---------------------------------------------------------------------------
# Setup: add project root to path
# ---------------------------------------------------------------------------

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("wilden_pipeline")

# ---------------------------------------------------------------------------
# Paths and config
# ---------------------------------------------------------------------------

CONFIG_PATH = project_root / "config" / "wilden_base.yaml"
SOURCE_CONFIG_PATH = project_root / "config" / "sources" / "wos.yaml"
DATA_PATH = project_root / "data" / "raw" / "wilden_march1991.xlsx"
COOC_CONFIG_PATH = project_root / "config" / "models" / "cooccurrence.yaml"
CLASSICAL_CONFIG_PATH = project_root / "config" / "models" / "classical.yaml"
BERTOPIC_CONFIG_PATH = project_root / "config" / "models" / "bertopic.yaml"
EVAL_CONFIG_PATH = project_root / "config" / "evaluation.yaml"
TEMPORAL_CONFIG_PATH = project_root / "config" / "temporal.yaml"


def main(skip_bertopic: bool = False, only_fast: bool = False) -> None:
    t_total = time.time()
    log.info("=" * 70)
    log.info("WILDEN (March 1991) REPLICATION PIPELINE")
    log.info("Dataset: %s", DATA_PATH)
    log.info("Config:  %s", CONFIG_PATH)
    log.info("=" * 70)

    # -------------------------------------------------------------------
    # Part 1: Ingestion
    # -------------------------------------------------------------------
    log.info("\n[PART 1] Ingestion")
    t0 = time.time()
    from src.config import get_settings, load_source_config
    from src.ingestion.wos import WoSLoader

    settings = get_settings(CONFIG_PATH)
    source_config = load_source_config(SOURCE_CONFIG_PATH)
    loader = WoSLoader(source_config, settings)
    run_id = loader.compute_run_id(DATA_PATH, SOURCE_CONFIG_PATH)
    papers = loader.load(DATA_PATH)

    log.info("run_id:       %s", run_id)
    log.info("Papers:       %d", len(papers))
    log.info("With abstract: %d", sum(1 for p in papers if p.abstract))
    log.info("Year range:   %d - %d",
             min(p.year for p in papers if p.year),
             max(p.year for p in papers if p.year))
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
            input_path=DATA_PATH,
            config_path=CONFIG_PATH,
        )

    log.info("Vocab size:   %d", len(corpus.vocab))
    log.info("Total tokens: %d", sum(len(t) for t in corpus.tokenized_docs.values()))
    log.info("Part 2 done in %.1fs", time.time() - t0)

    output_base = project_root / settings.paths.data_outputs / run_id
    output_base.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------
    # Part 3a: Co-occurrence (Track A — Leximancer replica)
    # -------------------------------------------------------------------
    log.info("\n[PART 3a] Co-occurrence analysis (Track A)")
    t0 = time.time()
    from src.text_mining.cooccurrence import ConceptExtractor, ConceptClustering, save_outputs as save_cooc

    with COOC_CONFIG_PATH.open() as f:
        cooc_config = yaml.safe_load(f)
    # Wilden corpus is ~7x larger than the Csikszentmihalyi corpus (3,876 vs 544);
    # bump frequency floors so the network keeps stable concepts and edges only.
    cooc_config["min_concept_freq"] = 8
    cooc_config["min_edge_weight"] = 4
    cooc_config["max_concepts"] = 250
    log.info("  [override] min_concept_freq=8, min_edge_weight=4, max_concepts=250 (wilden scale)")

    cooc_dir = output_base / "cooccurrence"
    extractor = ConceptExtractor(cooc_config, settings)
    graph = extractor.extract(corpus)
    log.info("Graph: %d nodes, %d edges", graph.number_of_nodes(), graph.number_of_edges())

    clustering = ConceptClustering(cooc_config, settings)
    cooc_result = clustering.cluster(graph, corpus, run_id, cooc_dir)
    save_cooc(cooc_result)
    log.info("Communities: %d", len(cooc_result.community_summaries))
    log.info("Part 3a done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Part 3c: Classical models (Track C — LSA, LDA, NMF)
    # -------------------------------------------------------------------
    log.info("\n[PART 3c] Classical topic modeling (Track C)")
    t0 = time.time()
    from src.text_mining.classical import ClassicalTopicModel, save_classical_outputs

    with CLASSICAL_CONFIG_PATH.open() as f:
        classical_config = yaml.safe_load(f)

    classical_dir = output_base / "classical"
    ctm = ClassicalTopicModel(classical_config, settings)
    tfidf = ctm.build_tfidf(corpus)
    log.info("TF-IDF: %s, sparsity=%.1f%%",
             tfidf.matrix.shape,
             100 * (1 - tfidf.matrix.nnz / (tfidf.matrix.shape[0] * tfidf.matrix.shape[1])))

    log.info("  Fitting LSA ...")
    lsa_result = ctm.fit_lsa(tfidf, corpus)
    log.info("  LSA: %d topics, coherence=%.4f", lsa_result.n_topics, lsa_result.optimal_coherence_mean)

    log.info("  Fitting NMF ...")
    nmf_result = ctm.fit_nmf(tfidf, corpus)
    log.info("  NMF: %d topics, coherence=%.4f", nmf_result.n_topics, nmf_result.optimal_coherence_mean)

    log.info("  Fitting LDA (slow — may take 10-30 min for this corpus size) ...")
    lda_result = ctm.fit_lda(tfidf, corpus)
    log.info("  LDA: %d topics, coherence=%.4f", lda_result.n_topics, lda_result.optimal_coherence_mean)

    save_classical_outputs(
        lda_result, nmf_result, tfidf,
        output_dir=classical_dir,
        lsa=lsa_result,
    )
    log.info("Part 3c done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Part 3b: BERTopic (Track B — neural topic modeling)
    # -------------------------------------------------------------------
    if not skip_bertopic and not only_fast:
        log.info("\n[PART 3b] BERTopic (Track B — may take 10-20 min for embeddings)")
        t0 = time.time()
        from src.text_mining.bertopic_model import BERTopicModel, save_outputs as save_bt

        with BERTOPIC_CONFIG_PATH.open() as f:
            bt_config = yaml.safe_load(f)

        bertopic_dir = output_base / "bertopic"
        bt_model = BERTopicModel(bt_config, settings)
        bt_result = bt_model.fit(corpus, run_id, bertopic_dir)
        save_bt(bt_result)
        n_topics = len([t for t in bt_result.topic_keywords if t != -1])
        n_outliers = int(bt_result.doc_topics["is_outlier"].sum())
        log.info("BERTopic: %d topics, %d outliers", n_topics, n_outliers)
        log.info("Part 3b done in %.1fs", time.time() - t0)
    else:
        log.info("\n[PART 3b] BERTopic — SKIPPED (--skip-bertopic or --only-fast)")

    # -------------------------------------------------------------------
    # Part 4: Temporal analysis
    # -------------------------------------------------------------------
    if not only_fast:
        log.info("\n[PART 4] Temporal analysis")
        t0 = time.time()
        from src.text_mining.temporal import TemporalAnalyzer
        from src.visualization.temporal_plots import (
            plot_connectivity_heatmap, plot_topic_trends,
            plot_four_panel_comparison,
        )

        with TEMPORAL_CONFIG_PATH.open() as f:
            temporal_config = yaml.safe_load(f)

        temporal_dir = output_base / "temporal"
        plots_dir = temporal_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        analyzer = TemporalAnalyzer(
            config_path=TEMPORAL_CONFIG_PATH,
            run_id=run_id,
            outputs_base=project_root / settings.paths.data_outputs,
            processed_dir=project_root / settings.paths.data_processed,
        )

        tables = analyzer.build_all_connectivity_tables()
        for track, ct in tables.items():
            log.info("  %s: %d years x %d topics", track, *ct.table.shape)

        written = analyzer.save_connectivity_outputs(tables, temporal_dir)
        for track, paths in written.items():
            for p in paths:
                log.info("  Saved: %s", p.name)

        # Heatmaps
        for track, ct in tables.items():
            plot_connectivity_heatmap(ct, save_path=plots_dir / f"connectivity_heatmap_{track}.html")
            plot_topic_trends(ct, settings=analyzer.settings, save_path=plots_dir / f"topic_trends_{track}.html")

        # Four-panel comparison figure
        import matplotlib
        matplotlib.use("Agg")
        fig4 = plot_four_panel_comparison(tables, save_path=plots_dir / "four_panel_comparison.png")
        import matplotlib.pyplot as plt
        plt.close("all")

        log.info("Part 4 done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Part 5: Evaluation
    # -------------------------------------------------------------------
    if not only_fast:
        log.info("\n[PART 5] Model evaluation")
        t0 = time.time()
        from src.evaluation.comparison import ModelComparator
        from src.visualization.evaluation_plots import save_evaluation_plots
        import yaml as _yaml

        comparator = ModelComparator(
            config_path=EVAL_CONFIG_PATH,
            run_id=run_id,
            outputs_base=project_root / settings.paths.data_outputs,
            processed_dir=project_root / settings.paths.data_processed,
        )

        models = comparator.discover_models()
        log.info("Discovered %d models: %s", len(models), [m.name for m in models])

        report = comparator.run_all(models)
        log.info("Ranking: %s", " > ".join(report.ranked_models))
        log.info("Best model: %s (composite=%.4f)",
                 report.best_model,
                 max(ev.composite_score for ev in report.models))

        with EVAL_CONFIG_PATH.open() as f:
            eval_cfg = _yaml.safe_load(f)
        threshold = eval_cfg.get("comparison", {}).get("highlight_threshold", 0.5)

        plots_dir = project_root / settings.paths.data_outputs / run_id / "evaluation" / "plots"
        save_evaluation_plots(report, plots_dir, highlight_threshold=threshold)

        log.info("Part 5 done in %.1fs", time.time() - t0)

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    log.info("\n" + "=" * 70)
    log.info("WILDEN PIPELINE COMPLETE")
    log.info("run_id:  %s", run_id)
    log.info("Outputs: %s", output_base)
    log.info("Total elapsed: %.1fs", time.time() - t_total)
    log.info("=" * 70)

    # Write a run summary JSON
    summary = {
        "run_id": run_id,
        "dataset": str(DATA_PATH),
        "config": str(CONFIG_PATH),
        "n_papers_ingested": len(papers),
        "n_papers_with_abstract": sum(1 for p in papers if p.abstract),
        "year_range": [
            min(p.year for p in papers if p.year),
            max(p.year for p in papers if p.year),
        ],
        "vocab_size": len(corpus.vocab),
    }
    summary_path = output_base / "wilden_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Run summary: %s", summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wilden replication pipeline")
    parser.add_argument("--skip-bertopic", action="store_true",
                        help="Skip BERTopic (saves ~10-20 min)")
    parser.add_argument("--only-fast", action="store_true",
                        help="Run only ingestion, preprocessing, cooccurrence, classical")
    args = parser.parse_args()
    main(skip_bertopic=args.skip_bertopic, only_fast=args.only_fast)
