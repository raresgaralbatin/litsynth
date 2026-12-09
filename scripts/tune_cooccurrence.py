"""Grid-search co-occurrence parameters on a built corpus.

Co-occurrence quality has no single c_v-style metric. Instead we score each
grid cell on a composite of three signals from the constructed graph:

  modularity Q             — Newman–Girvan modularity of the reported partition
                             (Leiden, medoid of the production seed set; ≥ 0.4 ⇒
                             clear community structure). Also reported per cell:
                             stability_ari, the medoid's mean ARI to the other seeds.
  mean_cohesion_quality    — mean over communities of
                             (intra_cosine − nearest_external_cosine)
                             on the PPMI cosine matrix (Jurafsky & Martin
                             Ch. 5, second-order similarity)
  readability              — penalty if visible nodes / edges / community
                             count fall outside readable ranges

  score = modularity × max(0, mean_cohesion) × readability

The expensive step — spaCy noun-phrase extraction — runs ONCE with the most
permissive frequency floors. For each grid cell we then filter the resulting
graph (cheap) and re-cluster.

Tuned parameters:
    min_concept_freq        absolute floor on concept document frequency
    min_edge_weight         absolute floor on raw co-occurrence count
    louvain_resolution      higher → smaller / more communities

Outputs to data/tuning/cooccurrence_tuning_{run_id}.{csv,md,html}.

Usage:
    python scripts/tune_cooccurrence.py --dataset flow
    python scripts/tune_cooccurrence.py --dataset wilden
    python scripts/tune_cooccurrence.py --dataset csikszentmihalyi
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import yaml
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
for noisy in ("gensim", "umap", "hdbscan", "sentence_transformers",
              "transformers", "huggingface_hub", "httpx"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("tune_cooc")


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
    # v4 corpus (2026-09-08). Run as a sensitivity check: the production
    # values are documented defaults, not tuned; see cooccurrence.yaml.
    "csikszentmihalyi_v4": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v4.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
}

# Compact grid — extends in both directions from current defaults so the
# tuner can recommend tightening or loosening as needed for the corpus.
GRID = {
    "min_concept_freq":   [3, 4, 6, 9, 12],
    "min_edge_weight":    [2, 3, 4, 6],
    "louvain_resolution": [0.8, 1.0, 1.3, 1.6],
}

# Readability targets — broad ranges, only configurations far outside are penalised.
TARGET_N_COMMUNITIES = (4, 12)    # readable on a slide
TARGET_VISIBLE_NODES  = (50, 130)  # ≤90 is our pyvis cap; tuner sees the raw graph
TARGET_AVG_COMM_SIZE  = (5, 50)


# ---------------------------------------------------------------------------

def readability_bonus(n_comm: int, n_nodes: int, avg_size: float) -> float:
    """Return a multiplier in [0.2, 1.0] based on how "readable" a config is."""
    def score(value: float, lo: float, hi: float) -> float:
        if lo <= value <= hi:
            return 1.0
        return max(0.2, 1.0 - abs(value - (lo + hi) / 2) / ((hi - lo) * 2))
    return (
        score(n_comm, *TARGET_N_COMMUNITIES)
        * score(n_nodes, *TARGET_VISIBLE_NODES)
        * score(avg_size, *TARGET_AVG_COMM_SIZE)
    )


def _df_to_markdown_table(df: pd.DataFrame) -> str:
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dataset: str) -> None:
    cfg_path, data_rel, src_cfg_rel, loader_type = DATASET_PRESETS[dataset]
    config_path  = project_root / cfg_path
    data_path    = project_root / data_rel
    src_cfg_path = project_root / src_cfg_rel

    from src.config import get_settings, load_source_config
    from src.ingestion.base import ProcessedCorpus
    from src.text_mining.cooccurrence import (
        ConceptClustering,
        ConceptExtractor,
        compute_concept_similarity,
        community_cohesion_separation,
    )
    import networkx as nx

    settings = get_settings(config_path)
    src_cfg = load_source_config(src_cfg_path)
    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(src_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(src_cfg, settings)
    run_id = loader.compute_run_id(data_path, src_cfg_path)
    log.info("Dataset: %s, run_id: %s", dataset, run_id)

    processed_dir = project_root / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. Run the pipeline first: "
            f"python scripts/run_pipeline.py --dataset {dataset} --only-fast"
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)
    log.info("Corpus: %d documents", len(corpus.papers))

    # ---- One-shot full extraction with the most permissive params ------------
    # The grid will filter this graph rather than re-running spaCy each cell.
    cooc_cfg_path = project_root / "config" / "models" / "cooccurrence.yaml"
    with cooc_cfg_path.open() as f:
        base_cfg = yaml.safe_load(f)
    full_cfg = {
        **base_cfg,
        "min_concept_freq":     min(GRID["min_concept_freq"]),
        "min_edge_weight":      min(GRID["min_edge_weight"]),
        "min_concept_freq_pct": 0.0,
        "min_edge_weight_pct":  0.0,
        "max_concepts":         max(300, base_cfg.get("max_concepts", 200)),
        "louvain_resolution":   1.0,   # not used here; only used in the grid below
    }
    log.info("Building full graph with permissive floors "
             "(min_concept_freq=%d, min_edge_weight=%d, max_concepts=%d)…",
             full_cfg["min_concept_freq"], full_cfg["min_edge_weight"],
             full_cfg["max_concepts"])
    t0 = time.time()
    full_extractor = ConceptExtractor(full_cfg, settings)
    full_graph = full_extractor.extract(corpus)
    log.info("  graph: %d nodes, %d edges in %.1fs",
             full_graph.number_of_nodes(), full_graph.number_of_edges(),
             time.time() - t0)

    # Node attribute: document_frequency (already stored by extractor).
    # Edge attribute: raw_count + pmi_score (already stored).

    # Cosine matrix on the full graph — recomputed per cell since the
    # node set changes; cheap (≤0.5s for ≤300 concepts).

    # ---- Grid -----------------------------------------------------------------
    grid = list(product(*GRID.values()))
    log.info("Grid size: %d configurations", len(grid))

    rows = []
    for i, (mcf, mew, res) in enumerate(grid, start=1):
        t_cell = time.time()

        # Filter nodes by document_frequency
        keep_nodes = {
            n for n, d in full_graph.nodes(data=True)
            if d.get("document_frequency", 0) >= mcf
        }
        # Filter edges by raw_count AND nodes
        sub = nx.Graph()
        for n in keep_nodes:
            sub.add_node(n, **full_graph.nodes[n])
        for u, v, d in full_graph.edges(data=True):
            if u in keep_nodes and v in keep_nodes \
                    and d.get("raw_count", 0) >= mew \
                    and d.get("pmi_score", 0) > 0:
                sub.add_edge(u, v, **d)

        n_nodes = sub.number_of_nodes()
        n_edges = sub.number_of_edges()
        if n_nodes < 5 or n_edges < 3:
            log.warning("[%d/%d] mcf=%d mew=%d res=%.1f → degenerate (%d nodes, %d edges)",
                        i, len(grid), mcf, mew, res, n_nodes, n_edges)
            rows.append({
                "min_concept_freq": mcf, "min_edge_weight": mew,
                "louvain_resolution": res,
                "n_nodes": n_nodes, "n_edges": n_edges,
                "n_communities": 0, "modularity": 0.0,
                "mean_intra_cosine": 0.0, "mean_cohesion_quality": 0.0,
                "readability": 0.0, "score": 0.0,
                "elapsed_s": round(time.time() - t_cell, 1),
            })
            continue

        # The reported partition: Leiden, medoid over the production seed set
        # (config/models/cooccurrence.yaml: partition_selection=medoid,
        # n_partition_seeds). Scored exactly as the pipeline reports it, so the
        # grid compares what the report would show for each cell. Until
        # 2026-09-10 this was a single Louvain run at seed 42.
        cell_cfg = {**base_cfg, "louvain_resolution": res,
                    "community_algorithm": "leiden", "main_algorithm": "leiden",
                    "partition_selection": "medoid"}
        clusterer = ConceptClustering(cell_cfg, settings)
        partition, cands = clusterer._medoid_leiden_partition(
            sub, base_seed=settings.reproducibility.random_seed
        )
        try:
            modularity = ConceptClustering._modularity(sub, partition, res)
        except Exception:
            modularity = float("nan")
        stability_ari = float(cands["mean_ari"][cands["selected_index"]])
        n_comm = len(set(partition.values()))
        sizes = pd.Series(list(partition.values())).value_counts()
        avg_size = float(sizes.mean())

        # Cohesion via PPMI cosine
        cosine, cos_concepts = compute_concept_similarity(sub)
        cohesion = community_cohesion_separation(cosine, cos_concepts, partition)
        intra_vals = [c["intra_cosine_mean"] for c in cohesion.values()
                      if c["intra_cosine_mean"] is not None]
        quality_vals = [c["cohesion_quality"] for c in cohesion.values()
                        if c["cohesion_quality"] is not None]
        mean_intra = float(np.mean(intra_vals)) if intra_vals else 0.0
        mean_quality = float(np.mean(quality_vals)) if quality_vals else 0.0

        readability = readability_bonus(n_comm, n_nodes, avg_size)

        # Composite score — modularity × max(0, cohesion) × readability
        score = max(0.0, modularity) * max(0.0, mean_quality) * readability

        log.info(
            "[%2d/%d] mcf=%d mew=%d res=%.1f → %d nodes %d edges, "
            "K=%d Q=%.3f intra=%.3f Δ=%+.3f read=%.2f score=%.4f (%.1fs)",
            i, len(grid), mcf, mew, res, n_nodes, n_edges,
            n_comm, modularity, mean_intra, mean_quality, readability, score,
            time.time() - t_cell,
        )
        rows.append({
            "min_concept_freq": mcf, "min_edge_weight": mew,
            "louvain_resolution": res,
            "n_nodes": n_nodes, "n_edges": n_edges,
            "n_communities": n_comm, "avg_comm_size": round(avg_size, 1),
            "modularity": round(modularity, 4),
            "stability_ari": round(stability_ari, 4),
            "mean_intra_cosine": round(mean_intra, 4),
            "mean_cohesion_quality": round(mean_quality, 4),
            "readability": round(readability, 3),
            "score": round(score, 4),
            "elapsed_s": round(time.time() - t_cell, 1),
        })

    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

    # ---- Persist --------------------------------------------------------------
    tuning_dir = project_root / "data" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    base = tuning_dir / f"cooccurrence_tuning_{run_id}"
    df.to_csv(base.with_suffix(".csv"), index=False)

    # Markdown report
    top = df.head(5)
    chosen = top.iloc[0] if len(top) else None
    md_lines = [
        f"# Co-occurrence tuning report — {dataset.upper()}",
        "",
        f"**run_id:** `{run_id}`  ",
        f"**Grid size:** {len(df)} configurations  ",
        "",
        "## Score recipe",
        "",
        "`score = modularity × max(0, mean_cohesion_quality) × readability`",
        "",
        "- **modularity** — Newman–Girvan Q of the reported partition (Leiden, medoid of "
        "the production seed set); ≥ 0.4 = clear community structure.",
        "- **stability_ari** — mean Adjusted Rand Index of the medoid to the other seeded "
        "runs of the same cell (the pipeline's stability diagnostic); reported, not scored.",
        "- **mean_cohesion_quality** — mean over communities of "
        "(intra_cosine − nearest_external_cosine) on the PPMI cosine matrix; "
        "higher = communities are internally tight and externally distinct.",
        "- **readability** — multiplicative penalty if n_communities, n_nodes "
        f"or avg_comm_size fall outside readable ranges "
        f"({TARGET_N_COMMUNITIES[0]}–{TARGET_N_COMMUNITIES[1]} communities, "
        f"{TARGET_VISIBLE_NODES[0]}–{TARGET_VISIBLE_NODES[1]} nodes, "
        f"{TARGET_AVG_COMM_SIZE[0]}–{TARGET_AVG_COMM_SIZE[1]} avg community size).",
        "",
        "## Recommended configuration",
        "",
    ]
    if chosen is not None:
        md_lines += [
            f"```yaml",
            f"min_concept_freq:   {int(chosen['min_concept_freq'])}",
            f"min_edge_weight:    {int(chosen['min_edge_weight'])}",
            f"louvain_resolution: {chosen['louvain_resolution']}",
            f"```",
            "",
            f"→ {int(chosen['n_communities'])} communities of avg "
            f"{chosen['avg_comm_size']} concepts; "
            f"modularity {chosen['modularity']:.3f}, "
            f"mean cohesion {chosen['mean_cohesion_quality']:+.3f}.",
            "",
        ]
    md_lines += [
        "## Top 5 by composite score",
        "",
        _df_to_markdown_table(top),
        "",
        "## Full grid (sorted by score)",
        "",
        _df_to_markdown_table(df),
        "",
    ]
    base.with_suffix(".md").write_text("\n".join(md_lines))

    # HTML scatter — modularity vs cohesion, point size = score
    try:
        import plotly.express as px
        plot_df = df[df["score"] > 0].copy()
        if len(plot_df):
            fig = px.scatter(
                plot_df,
                x="modularity",
                y="mean_cohesion_quality",
                size="score",
                color="n_communities",
                hover_data=[
                    "min_concept_freq", "min_edge_weight",
                    "louvain_resolution", "n_nodes", "readability"
                ],
                title=f"Co-occurrence tuning — {dataset.upper()}<br>"
                      "<sub>Each point is a (min_concept_freq, min_edge_weight, "
                      "louvain_resolution) combination. Bigger = higher score.</sub>",
                template="plotly_white",
                color_continuous_scale="Viridis",
                labels={
                    "modularity": "Modularity Q",
                    "mean_cohesion_quality": "Mean cohesion quality (intra − nearest external)",
                    "n_communities": "Communities",
                },
            )
            fig.update_traces(marker=dict(line=dict(width=1, color="DarkSlateGrey")))
            fig.write_html(str(base.with_suffix(".html")))
    except ImportError:
        log.warning("plotly not installed — skipping HTML scatter")

    log.info("Saved: %s.{csv,md,html}", base.relative_to(project_root))
    if chosen is not None:
        log.info(
            "Recommended: min_concept_freq=%d, min_edge_weight=%d, "
            "louvain_resolution=%.1f → %d communities, Q=%.3f, Δ=%+.3f",
            int(chosen["min_concept_freq"]),
            int(chosen["min_edge_weight"]),
            chosen["louvain_resolution"],
            int(chosen["n_communities"]),
            chosen["modularity"],
            chosen["mean_cohesion_quality"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Grid-search co-occurrence params on a built corpus."
    )
    parser.add_argument(
        "--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True
    )
    args = parser.parse_args()
    main(args.dataset)
