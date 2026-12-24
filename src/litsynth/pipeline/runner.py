"""The full text-mining pipeline for one dataset.

Stages. 2 and 3 are skipped when their artefacts already exist, so an interrupted run
resumes where it stopped. 4 to 6 and the run summary are always written again. A failure
in 4 to 6 is logged and the run goes on:

  1   Ingestion          source adapter → canonical ``Paper`` records
  2   Preprocessing      spaCy + gensim Phrases → ``ProcessedCorpus`` (cached)
  3a  Co-occurrence      Track A: concept network + community detection
  3c  Classical models   Track C: NMF (production), optionally LSA + LDA
  3b  BERTopic           Track B: embeddings → UMAP → HDBSCAN → c-TF-IDF
  4   Temporal           connectivity tables, dynamic topics, trend charts
  5   Diachronic drift   year-windowed PPMI neighbourhoods of central terms
  6   Paper index        per-method paper tables + cross-method table

All outputs go to ``data/outputs/{run_id}/``. The run_id is a digest of the corpus,
the stop lists, the preprocessing settings and the model settings (see
``DataLoader._digest_run_inputs``), so a change to one of them starts a new folder.
The settings of stages 4 and 5 are not part of it: changing them overwrites the
earlier output of those two stages.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from litsynth.config import Settings, resolve_spacy_model
from litsynth.datasets import Dataset
from litsynth.ingestion.base import ProcessedCorpus
from litsynth.preprocessing.pipeline import Preprocessor, has_abstract

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineOptions:
    """Which optional parts of the pipeline to run."""

    skip_bertopic: bool = False
    # Ingestion, preprocessing, co-occurrence and classical only.
    only_fast: bool = False
    # Fit LSA and LDA next to NMF (the report's method comparison; adds ~30-40 min).
    research_classical: bool = False
    # Generate the diachronic LLM narratives; None follows config/diachronic.yaml.
    diachronic_llm: bool | None = None


def _model_config(settings: Settings, name: str) -> dict[str, Any]:
    """Load a model YAML from the study's ``paths.model_configs`` directory.

    This is the directory the run identifier digests, so the parameters used are
    always the parameters hashed.
    """
    path = settings.paths.model_configs / name
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_pipeline(dataset: Dataset, options: PipelineOptions = PipelineOptions()) -> str:
    """Run every stage for ``dataset`` and return the run_id."""
    t_total = time.time()
    log.info("=" * 70)
    log.info("PIPELINE: %s", dataset.label)
    log.info("Dataset: %s (%s)", dataset.name, dataset.data)
    log.info("Config:  %s", dataset.config)
    log.info("=" * 70)

    # ------------------------------------------------------------------
    # 1. Ingestion
    # ------------------------------------------------------------------
    t0 = time.time()
    settings = dataset.settings()
    loader = dataset.make_loader(settings)
    run_id = loader.compute_run_id(dataset.data, dataset.source_config)
    papers = loader.load(dataset.data)

    years = [p.year for p in papers if p.year is not None]
    log.info("[1] run_id=%s  papers=%d  with abstract=%d  years=%s  (%.1fs)",
             run_id, len(papers), sum(1 for p in papers if has_abstract(p)),
             f"{min(years)}-{max(years)}" if years else "none", time.time() - t0)

    # ------------------------------------------------------------------
    # 2. Preprocessing (cached per run_id in data/processed/)
    # ------------------------------------------------------------------
    t0 = time.time()
    processed_dir = settings.paths.data_processed
    if ProcessedCorpus.cache_exists(run_id, processed_dir):
        log.info("[2] cache hit: loading ProcessedCorpus from disk")
        corpus = ProcessedCorpus.load(run_id, processed_dir)
    else:
        corpus = Preprocessor(settings).process(
            papers, run_id=run_id, input_path=dataset.data, config_path=dataset.config,
        )
    log.info("[2] vocab=%d  documents=%d  tokens=%d  (%.1fs)",
             len(corpus.vocab), len(corpus.tokenized_docs),
             sum(len(t) for t in corpus.tokenized_docs.values()), time.time() - t0)

    output_base = settings.paths.data_outputs / run_id
    output_base.mkdir(parents=True, exist_ok=True)

    _cooccurrence(settings, corpus, run_id, output_base / "cooccurrence")
    _classical(settings, corpus, output_base / "classical", options.research_classical)
    if options.skip_bertopic or options.only_fast:
        log.info("[3b] BERTopic skipped (--skip-bertopic / --only-fast)")
    else:
        _bertopic(settings, corpus, run_id, output_base / "bertopic")

    has_bertopic = (output_base / "bertopic" / "topic_keywords.json").exists()
    has_cooc = (output_base / "cooccurrence" / "community_summary.json").exists()

    # ------------------------------------------------------------------
    # 4-6. Downstream stages. A failure here is logged, not raised: the
    # topic-model artefacts above are complete and worth keeping.
    # ------------------------------------------------------------------
    if has_bertopic:
        from litsynth.pipeline.temporal import run_temporal

        _guarded("[4] temporal", lambda: run_temporal(
            run_id, dataset=dataset.name, outputs_dir=settings.paths.data_outputs,
            processed_dir=processed_dir))
    else:
        log.info("[4] temporal skipped (no BERTopic output)")

    if has_cooc:
        from litsynth.pipeline.diachronic import run_diachronic

        _guarded("[5] diachronic", lambda: run_diachronic(
            run_id, dataset=dataset.name, outputs_dir=settings.paths.data_outputs,
            processed_dir=processed_dir, use_llm=options.diachronic_llm))
    else:
        log.info("[5] diachronic skipped (no co-occurrence output)")

    if has_bertopic:
        from litsynth.pipeline.paper_index import build_paper_index

        ids_from = dataset.data if dataset.data.suffix == ".csv" else None
        _guarded("[6] paper index", lambda: build_paper_index(
            run_id, ids_from=ids_from, outputs_dir=settings.paths.data_outputs,
            processed_dir=processed_dir))
    else:
        log.info("[6] paper index skipped (no BERTopic output)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary = {
        "run_id": run_id,
        "label": dataset.label,
        "dataset": str(dataset.data),
        "config": str(dataset.config),
        "n_papers_ingested": len(papers),
        "n_papers_with_abstract": sum(1 for p in papers if p.abstract),
        "year_range": [min(years), max(years)] if years else None,
        "vocab_size": len(corpus.vocab),
        # Both are part of run_id only when they differ from the reported runs
        # (seed 42, configured spaCy model installed); recorded here always.
        "random_seed": settings.reproducibility.random_seed,
        "spacy_model": resolve_spacy_model(settings.preprocessing),
        "elapsed_seconds": round(time.time() - t_total, 1),
    }
    (output_base / "run_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("=" * 70)
    log.info("PIPELINE COMPLETE: run_id=%s  outputs=%s  (%.1fs)",
             run_id, output_base, time.time() - t_total)
    return run_id


def _guarded(name: str, stage: Any) -> None:
    """Run a downstream stage; log its failure instead of aborting the run."""
    t0 = time.time()
    try:
        stage()
        log.info("%s done (%.1fs)", name, time.time() - t0)
    except Exception:  # noqa: BLE001 — any stage failure is reported, the run is kept
        log.exception("%s failed; continuing", name)


def _cooccurrence(settings: Settings, corpus: ProcessedCorpus, run_id: str, out_dir: Path) -> None:
    """Track A: concept extraction → PMI network → community detection."""
    if (out_dir / "community_summary.json").exists():
        log.info("[3a] co-occurrence artefacts present; skipping")
        return
    from litsynth.text_mining.cooccurrence import ConceptClustering, ConceptExtractor
    from litsynth.text_mining.cooccurrence import save_outputs as save_cooc

    t0 = time.time()
    # No corpus-size override: cooccurrence.yaml uses corpus-proportional floors
    # (min_concept_freq_pct, min_edge_weight_pct), so thresholds scale with n_docs.
    cfg = _model_config(settings, "cooccurrence.yaml")
    graph = ConceptExtractor(cfg, settings).extract(corpus)
    log.info("[3a] graph: %d nodes, %d edges", graph.number_of_nodes(), graph.number_of_edges())
    result = ConceptClustering(cfg, settings).cluster(graph, corpus, run_id, out_dir)
    # save_outputs also writes the community tables (litsynth.text_mining.community_tables).
    save_cooc(result)
    log.info("[3a] %d communities (%.1fs)", len(result.community_summaries), time.time() - t0)


def _classical(settings: Settings, corpus: ProcessedCorpus, out_dir: Path,
               research_classical: bool) -> None:
    """Track C: TF-IDF → NMF (always), LSA and LDA when enabled."""
    # NMF always runs, so its artefact is the resume sentinel.
    if (out_dir / "nmf_topic_words.json").exists():
        log.info("[3c] classical artefacts present; skipping")
        return
    from litsynth.text_mining.classical import ClassicalTopicModel, save_classical_outputs
    from litsynth.visualization.topic_plots import save_classical_plots

    t0 = time.time()
    cfg = _model_config(settings, "classical.yaml")
    methods = ["lsa", "lda", "nmf"] if research_classical else list(cfg.get("enabled_methods", ["nmf"]))
    if "nmf" not in methods:
        methods.append("nmf")  # the production anchor is not optional
    log.info("[3c] classical methods: %s", methods)

    model = ClassicalTopicModel(cfg, settings)
    tfidf = model.build_tfidf(corpus)
    rows, cols = tfidf.matrix.shape
    log.info("[3c] TF-IDF %s, sparsity %.1f%%", tfidf.matrix.shape,
             100 * (1 - tfidf.matrix.nnz / (rows * cols)))

    lsa = model.fit_lsa(tfidf, corpus) if "lsa" in methods else None
    nmf = model.fit_nmf(tfidf, corpus)
    lda = model.fit_lda(tfidf, corpus) if "lda" in methods else None
    for name, fit in (("LSA", lsa), ("NMF", nmf), ("LDA", lda)):
        if fit is not None:
            log.info("[3c] %s: %d topics, coherence %.4f", name, fit.n_topics,
                     fit.optimal_coherence_mean)

    save_classical_outputs(nmf, tfidf, lda=lda, lsa=lsa, output_dir=out_dir)
    save_classical_plots(nmf, lda=lda, lsa=lsa, output_dir=out_dir)
    log.info("[3c] done (%.1fs)", time.time() - t0)


def _bertopic(settings: Settings, corpus: ProcessedCorpus, run_id: str, out_dir: Path) -> None:
    """Track B: document embeddings → UMAP → HDBSCAN → c-TF-IDF topic words."""
    if (out_dir / "topic_barchart.html").exists():
        log.info("[3b] BERTopic artefacts present; skipping")
        return
    from litsynth.text_mining.bertopic_model import BERTopicModel
    from litsynth.text_mining.bertopic_model import save_outputs as save_bt
    from litsynth.visualization.topic_plots import save_topic_plots

    t0 = time.time()
    result = BERTopicModel(_model_config(settings, "bertopic.yaml"), settings).fit(
        corpus, run_id, out_dir)
    save_bt(result)
    save_topic_plots(result, corpus)
    n_topics = len([t for t in result.topic_keywords if t != -1])
    log.info("[3b] %d topics, %d outliers (%.1fs)", n_topics,
             int(result.doc_topics["is_outlier"].sum()), time.time() - t0)
