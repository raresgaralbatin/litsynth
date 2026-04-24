"""One-off: regenerate classical wordcloud + coherence_grid.html for an existing run.

Re-fits LSA/LDA/NMF at the previously-discovered optimal n_topics (single fit,
no grid search) so we can call ``save_classical_plots`` without the 2-hour
LDA grid. Coherence grid HTML uses the existing per-n_topics CSVs on disk.

Usage:
    python scripts/regenerate_classical_plots.py --dataset wilden
    python scripts/regenerate_classical_plots.py --dataset flow
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import yaml
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("regen")


DATASET_PRESETS = {
    "flow": {
        "config": project_root / "config" / "base.yaml",
        "data": project_root / "data" / "raw" / "wos.xls",
    },
    "wilden": {
        "config": project_root / "config" / "wilden_base.yaml",
        "data": project_root / "data" / "raw" / "wilden_march1991.xlsx",
    },
}


def main(dataset: str) -> None:
    preset = DATASET_PRESETS[dataset]
    config_path = preset["config"]
    data_path = preset["data"]

    from src.config import get_settings, load_source_config
    from src.ingestion.wos import WoSLoader
    from src.ingestion.base import ProcessedCorpus
    from src.text_mining.classical import ClassicalTopicModel

    settings = get_settings(config_path)
    source_config = load_source_config(project_root / "config" / "sources" / "wos.yaml")
    loader = WoSLoader(source_config, settings)
    run_id = loader.compute_run_id(
        data_path, project_root / "config" / "sources" / "wos.yaml"
    )
    log.info("run_id: %s", run_id)

    processed_dir = project_root / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. Run the pipeline first."
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)
    log.info("Corpus: %d documents, %d vocab",
             len(corpus.tokenized_docs), len(corpus.vocab))

    classical_dir = (
        project_root / settings.paths.data_outputs / run_id / "classical"
    )

    # Discover the previously-selected optimal n_topics from saved JSONs.
    optimals = {}
    for method in ["lsa", "lda", "nmf"]:
        p = classical_dir / f"{method}_topic_words.json"
        if not p.exists():
            raise SystemExit(f"Missing {p} — run the full pipeline first.")
        optimals[method] = len(json.loads(p.read_text()))
    log.info("Optimal n_topics: LSA=%d, LDA=%d, NMF=%d",
             optimals["lsa"], optimals["lda"], optimals["nmf"])

    # Load classical config and pin grid to the single optimal value per method
    # so each fit_*() runs once instead of doing a full grid search.
    with (project_root / "config" / "models" / "classical.yaml").open() as f:
        classical_config = yaml.safe_load(f)
    for method in ["lsa", "lda", "nmf"]:
        opt = optimals[method]
        classical_config[method]["n_topics_min"] = opt
        classical_config[method]["n_topics_max"] = opt

    ctm = ClassicalTopicModel(classical_config, settings)

    log.info("Building TF-IDF…")
    t0 = time.time()
    tfidf = ctm.build_tfidf(corpus)
    log.info("  %s in %.1fs", tfidf.matrix.shape, time.time() - t0)

    log.info("Fitting LSA at n_topics=%d…", optimals["lsa"])
    t0 = time.time()
    lsa = ctm.fit_lsa(tfidf, corpus)
    log.info("  done in %.1fs", time.time() - t0)

    log.info("Fitting NMF at n_topics=%d…", optimals["nmf"])
    t0 = time.time()
    nmf = ctm.fit_nmf(tfidf, corpus)
    log.info("  done in %.1fs", time.time() - t0)

    log.info("Fitting LDA at n_topics=%d (single fit, no grid)…", optimals["lda"])
    t0 = time.time()
    lda = ctm.fit_lda(tfidf, corpus)
    log.info("  done in %.1fs", time.time() - t0)

    # Save plots. save_classical_plots writes coherence_grid.html (built from
    # the in-memory coherence_scores dict — single point per method, but works)
    # and {method}_wordclouds.png for LSA/LDA/NMF.
    from src.visualization.topic_plots import save_classical_plots

    log.info("Saving classical plots to %s …", classical_dir)
    save_classical_plots(lda, nmf, output_dir=classical_dir, lsa=lsa)
    log.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_PRESETS.keys()),
        required=True,
    )
    args = parser.parse_args()
    main(args.dataset)
