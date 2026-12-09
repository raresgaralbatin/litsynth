"""Grid-search BERTopic hyperparameters on the preprocessed corpus.

We fix the embedding model (SPECTER) and tune the three parameters that
dominate topic-fit quality on a small academic corpus:

    umap.n_neighbors          ∈ {10, 15, 20}
    hdbscan.min_cluster_size  ∈ {8, 12, 15, 20}
    hdbscan.min_samples       ∈ {3, 5}

For each combination we compute:

    n_topics           — number of non-outlier topics discovered
    outlier_pct        — % of documents HDBSCAN could not place
    coherence_c_v      — gensim c_v on the topic top-10 keywords
                         (correlates best with human topic interpretability,
                         per Röder, Both & Hinneburg 2015)
    diversity          — Dieng et al. 2020 topic-word uniqueness

A composite ``score`` ranks the configurations:

    score = coherence × diversity × topic_count_penalty

where topic_count_penalty in [0, 1] penalises both extreme over-fragmentation
(>30 topics) and under-fragmentation (<8 topics).

Embeddings are computed once and reused across all grid cells; UMAP+HDBSCAN
fits are cheap (~1-2 s on the flow corpus). Total runtime on flow ≈ 2-3 min.

Outputs to ``data/tuning/``:

    bertopic_tuning_{run_id}.csv   — full grid + metrics
    bertopic_tuning_{run_id}.html  — coherence-vs-n_topics scatter
    bertopic_tuning_{run_id}.md    — written summary + recommended params

Usage:
    python scripts/tune_bertopic.py --dataset flow
    python scripts/tune_bertopic.py --dataset wilden
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("tune_bertopic")

# Suppress noisy library logs that drown out the tuning progress.
for noisy in ("gensim", "BERTopic", "umap", "hdbscan", "sentence_transformers",
              "transformers", "httpx", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


DATASET_PRESETS = {
    "flow":   ("config/base.yaml",        "data/raw/wos.xls",
               "config/sources/wos.yaml", "wos"),
    "wilden": ("config/wilden_base.yaml", "data/raw/wilden_source_enhanced",
               "config/sources/wos.yaml", "wos"),
    "csikszentmihalyi": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
    # v3 corpus (2026-09-08): placeholder abstracts recovered where they
    # exist, near-duplicates removed. See scripts/curate_csikszentmihalyi.py.
    "csikszentmihalyi_v3": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v3.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
    # v4 (2026-09-08): corrected citation check and near-duplicate key.
    "csikszentmihalyi_v4": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v4.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
}


# ---------------------------------------------------------------------------
# Grid definition — kept compact so the script finishes in minutes.
# Edit GRID below if you want to widen the search.
# ---------------------------------------------------------------------------
GRID = {
    "min_cluster_size": [8, 12, 15, 20],
    "n_neighbors":      [10, 15, 20],
    "min_samples":      [3, 5],
}
# Extended grid for large corpora (>2000 docs) where the small-corpus optimum
# of min_cluster_size=15 saturates. Activated by `--grid extended`.
GRID_EXTENDED = {
    "min_cluster_size": [20, 30, 50, 75],
    "n_neighbors":      [15, 20, 30],
    "min_samples":      [5, 10],
}
EXTENDED_GRID = False  # toggled by --grid extended
# UMAP min_dist is held at 0.0 throughout — for clustering inputs we always
# want UMAP to pack points as tightly as possible (the BERTopic recipe).
UMAP_MIN_DIST   = 0.0
UMAP_COMPONENTS = 5
RANDOM_STATE    = 42
TOP_N_WORDS     = 10  # for coherence + diversity calculations


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------

def topic_count_penalty(n_topics: int, lo: int = 8, hi: int = 30) -> float:
    """Penalise topic counts outside [lo, hi]. Returns a multiplier in [0, 1]."""
    if n_topics < lo:
        return n_topics / lo
    if n_topics > hi:
        return max(0.2, hi / n_topics)
    return 1.0


def compute_diversity(top_words_per_topic: list[list[str]], topn: int = 10) -> float:
    """Topic diversity (Dieng et al. 2020): unique top-N words / (n_topics × topN).

    1.0 = every word is unique across topics; 0.1 = topics share most words.
    """
    if not top_words_per_topic:
        return 0.0
    flat = [w for topic in top_words_per_topic for w in topic[:topn]]
    if not flat:
        return 0.0
    return len(set(flat)) / len(flat)


def compute_coherence(
    top_words_per_topic: list[list[str]],
    tokenized_corpus: list[list[str]],
    dictionary,
) -> float:
    """Gensim c_v coherence — the metric most correlated with human judgment."""
    from gensim.models.coherencemodel import CoherenceModel
    if not top_words_per_topic:
        return float("nan")
    cm = CoherenceModel(
        topics=top_words_per_topic,
        texts=tokenized_corpus,
        dictionary=dictionary,
        coherence="c_v",
        topn=TOP_N_WORDS,
        processes=1,
    )
    return float(cm.get_coherence())


# ---------------------------------------------------------------------------
# Single grid-cell evaluation
# ---------------------------------------------------------------------------

def evaluate_cell(
    embeddings: np.ndarray,
    texts: list[str],
    tokenized_corpus: list[list[str]],
    dictionary,
    min_cluster_size: int,
    n_neighbors: int,
    min_samples: int,
) -> dict:
    """Run UMAP → HDBSCAN → BERTopic for one config and compute metrics."""
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN

    t0 = time.time()

    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=UMAP_COMPONENTS,
        min_dist=UMAP_MIN_DIST,
        metric="cosine",
        random_state=RANDOM_STATE,
        verbose=False,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method="eom",
        prediction_data=True,
    )
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        top_n_words=TOP_N_WORDS,
        calculate_probabilities=False,
        verbose=False,
    )
    assignments, _ = topic_model.fit_transform(texts, embeddings=embeddings)

    topic_info = topic_model.get_topic_info()
    n_topics = int((topic_info["Topic"] != -1).sum())
    n_outliers = int(sum(1 for t in assignments if t == -1))
    outlier_pct = round(100.0 * n_outliers / len(assignments), 1)

    if n_topics == 0:
        return {
            "min_cluster_size": min_cluster_size,
            "n_neighbors": n_neighbors,
            "min_samples": min_samples,
            "n_topics": 0,
            "outlier_pct": outlier_pct,
            "coherence_c_v": float("nan"),
            "diversity": float("nan"),
            "score": 0.0,
            "elapsed_s": round(time.time() - t0, 1),
        }

    top_words_per_topic = [
        [w for w, _ in topic_model.get_topic(t)[:TOP_N_WORDS]]
        for t in sorted(t for t in topic_model.get_topics() if t != -1)
    ]

    coherence = compute_coherence(top_words_per_topic, tokenized_corpus, dictionary)
    diversity = compute_diversity(top_words_per_topic, topn=TOP_N_WORDS)

    score = (
        (0.0 if np.isnan(coherence) else coherence)
        * (0.0 if np.isnan(diversity) else diversity)
        * topic_count_penalty(n_topics)
    )

    return {
        "min_cluster_size": min_cluster_size,
        "n_neighbors": n_neighbors,
        "min_samples": min_samples,
        "n_topics": n_topics,
        "outlier_pct": outlier_pct,
        "coherence_c_v": round(coherence, 4),
        "diversity": round(diversity, 4),
        "score": round(score, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_html_report(df: pd.DataFrame, path: Path, dataset_label: str) -> None:
    """Interactive scatter of coherence vs n_topics (color = outlier_pct)."""
    import plotly.express as px
    fig = px.scatter(
        df.dropna(subset=["coherence_c_v"]),
        x="n_topics",
        y="coherence_c_v",
        color="outlier_pct",
        size="diversity",
        hover_data=["min_cluster_size", "n_neighbors", "min_samples", "score"],
        title=(f"BERTopic tuning — {dataset_label}<br>"
               "<sub>Each point is one (min_cluster_size, n_neighbors, min_samples) "
               "combination. Bigger marker = higher topic-word diversity.</sub>"),
        color_continuous_scale="Viridis_r",
        labels={
            "n_topics":     "Number of topics",
            "coherence_c_v": "Coherence (c_v)",
            "outlier_pct":  "Outlier %",
            "diversity":    "Diversity",
        },
        template="plotly_white",
    )
    fig.update_traces(marker=dict(line=dict(width=1, color="DarkSlateGrey")))
    fig.write_html(str(path))


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Pure-stdlib pipe-table renderer (avoids the optional `tabulate` dep)."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep    = "|" + "|".join("---" for _ in cols) + "|"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("nan" if pd.isna(v) else f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def write_markdown_summary(df: pd.DataFrame, path: Path, dataset_label: str,
                           run_id: str) -> dict:
    """Pick the recommended config and write a concise human-readable report."""
    valid = df.dropna(subset=["score"]).query("score > 0")
    if len(valid) == 0:
        path.write_text("# BERTopic tuning report\n\nNo valid configurations found.\n")
        return {}

    by_score = valid.sort_values("score", ascending=False)
    by_coh   = valid.sort_values("coherence_c_v", ascending=False)
    chosen   = by_score.iloc[0].to_dict()

    md_lines = [
        f"# BERTopic tuning report — {dataset_label}",
        "",
        f"**run_id:** `{run_id}`  ",
        f"**Grid size:** {len(df)} configurations  ",
        f"**Top-N words for metrics:** {TOP_N_WORDS}",
        "",
        "## Metrics used",
        "",
        "- **coherence_c_v** — gensim c_v on the topic top-10 keywords. "
        "Empirically the best topic-quality metric per Röder, Both & "
        "Hinneburg (2015); range typically [0, 1], higher = better.",
        "- **diversity** — fraction of unique top-10 words across all topics "
        "(Dieng et al. 2020); higher = topics are about distinct things.",
        "- **outlier_pct** — % of papers HDBSCAN could not place. Some "
        "outliers are healthy (genuine off-topic papers); near-zero with "
        "many topics suggests forced clustering.",
        "- **score** — `coherence × diversity × penalty(n_topics)`, where the "
        "penalty discourages < 8 or > 30 topics on this corpus size.",
        "",
        "## Recommended configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| `hdbscan.min_cluster_size` | **{int(chosen['min_cluster_size'])}** |",
        f"| `umap.n_neighbors`         | **{int(chosen['n_neighbors'])}** |",
        f"| `hdbscan.min_samples`      | **{int(chosen['min_samples'])}** |",
        "",
        f"yields **{int(chosen['n_topics'])} topics** with c_v = "
        f"**{chosen['coherence_c_v']:.4f}**, diversity = "
        f"**{chosen['diversity']:.4f}**, "
        f"outliers = {chosen['outlier_pct']}%.",
        "",
        "## Top 5 by composite score",
        "",
        _df_to_markdown_table(by_score.head(5)),
        "",
        "## Top 5 by raw coherence",
        "",
        _df_to_markdown_table(by_coh.head(5)),
        "",
        "## Full grid (sorted by score)",
        "",
        _df_to_markdown_table(df.sort_values("score", ascending=False)),
        "",
    ]
    path.write_text("\n".join(md_lines))
    return chosen


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dataset: str) -> None:
    cfg_path, data_rel, src_cfg_rel, loader_type = DATASET_PRESETS[dataset]
    config_path    = project_root / cfg_path
    data_path      = project_root / data_rel
    src_cfg_path   = project_root / src_cfg_rel

    from src.config import get_settings, load_source_config
    from src.ingestion.base import ProcessedCorpus
    from gensim.corpora import Dictionary

    settings = get_settings(config_path)
    source_cfg = load_source_config(src_cfg_path)
    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(source_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(source_cfg, settings)
    run_id = loader.compute_run_id(data_path, src_cfg_path)
    log.info("Dataset: %s, run_id: %s", dataset, run_id)

    processed_dir = project_root / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. "
            f"Run the pipeline first: python scripts/run_pipeline.py --dataset {dataset}"
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)

    # Same input as the BERTopic step in the pipeline: title+abstract for
    # each paper that has an abstract. Tokenized corpus (for coherence)
    # is the spaCy-filtered tokens already in the cache.
    papers_with_text = [p for p in corpus.papers if p.abstract]
    texts = [
        ((p.title + " ") if p.title else "") + p.abstract
        for p in papers_with_text
    ]
    uids = [p.uid for p in papers_with_text]
    tokenized_corpus = [corpus.tokenized_docs[uid] for uid in uids]
    log.info("Texts: %d, vocab: %d", len(texts), len(corpus.vocab))

    # Build dictionary once for c_v coherence.
    dictionary = Dictionary(tokenized_corpus)

    # --- Embed once -------------------------------------------------------
    log.info("Computing SPECTER embeddings (one-shot — reused across grid)…")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("allenai-specter")
    t0 = time.time()
    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True,
    )
    log.info("  %d embeddings in %.1fs", len(embeddings), time.time() - t0)

    # --- Grid -------------------------------------------------------------
    grid_def = GRID_EXTENDED if EXTENDED_GRID else GRID
    grid = list(product(*grid_def.values()))
    log.info(
        "Grid: %s, size: %d configurations",
        "extended" if EXTENDED_GRID else "standard", len(grid),
    )

    rows = []
    for i, (min_cs, n_nb, min_s) in enumerate(grid, 1):
        log.info("[%d/%d] min_cs=%d, n_neighbors=%d, min_samples=%d ...",
                 i, len(grid), min_cs, n_nb, min_s)
        try:
            row = evaluate_cell(
                embeddings, texts, tokenized_corpus, dictionary,
                min_cluster_size=min_cs,
                n_neighbors=n_nb,
                min_samples=min_s,
            )
            log.info("  → %d topics, c_v=%.3f, div=%.3f, outliers=%.1f%%, "
                     "score=%.3f (%.1fs)",
                     row["n_topics"], row["coherence_c_v"], row["diversity"],
                     row["outlier_pct"], row["score"], row["elapsed_s"])
        except Exception as exc:
            log.warning("  failed: %s", exc)
            row = {"min_cluster_size": min_cs, "n_neighbors": n_nb,
                   "min_samples": min_s, "n_topics": 0, "outlier_pct": 100.0,
                   "coherence_c_v": float("nan"), "diversity": float("nan"),
                   "score": 0.0, "elapsed_s": 0.0}
        rows.append(row)

    df = pd.DataFrame(rows)

    # --- Persist ----------------------------------------------------------
    tuning_dir = project_root / "data" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    base = tuning_dir / f"bertopic_tuning_{run_id}"
    df.sort_values("score", ascending=False).to_csv(base.with_suffix(".csv"), index=False)
    write_html_report(df, base.with_suffix(".html"), dataset_label=dataset.upper())
    chosen = write_markdown_summary(df, base.with_suffix(".md"),
                                    dataset_label=dataset.upper(), run_id=run_id)

    log.info("Saved: %s.{csv,html,md}", base.relative_to(project_root))
    if chosen:
        log.info("Recommended config: min_cluster_size=%d, n_neighbors=%d, "
                 "min_samples=%d → %d topics, c_v=%.3f",
                 int(chosen["min_cluster_size"]),
                 int(chosen["n_neighbors"]),
                 int(chosen["min_samples"]),
                 int(chosen["n_topics"]),
                 chosen["coherence_c_v"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True,
    )
    parser.add_argument(
        "--grid", choices=("standard", "extended"), default="standard",
        help="`standard` (small-corpus grid) or `extended` (large-corpus grid).",
    )
    args = parser.parse_args()
    EXTENDED_GRID = args.grid == "extended"
    # The flag has to be a module global because evaluate_cell etc. read it.
    globals()["EXTENDED_GRID"] = EXTENDED_GRID
    main(args.dataset)
