"""The bibliometric analysis of one dataset, per time period (``litsynth bibliometrics``).

The corpus is read as ``Paper`` records through the dataset's adapter, numbered with
the shared ``paper_id``, and turned into the analysis frame
(``litsynth.bibliometrics.data.papers_to_frame``). Then, for every configured period:

1. parse every paper's reference list into canonical keys and merge near-duplicates;
2. bibliographic coupling network (papers sharing references) → Leiden clusters,
   TF-IDF themes, network map, bridging papers, cluster profile;
3. co-citation network (references cited together) → the same outputs;
4. main path analysis over the internal citation DAG (SPLC weights), plus the
   corridor of near-optimal paths.

Outputs go to ``data/outputs/bibliometrics/{dataset}_{bib_id}/`` where ``bib_id``
digests the corpus bytes, the source-format mapping and the validated config, so a
changed threshold never overwrites an earlier analysis. Paper ids are the shared ``paper_id`` contract
(``litsynth.ingestion.paper_ids``), so paper #N here is paper #N in the topic tables.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd

from litsynth.bibliometrics.config import (
    BibliometricsConfig,
    default_config_path,
    load_bibliometrics_config,
)
from litsynth.bibliometrics.data import (
    deduplicate_records,
    papers_to_frame,
    prepare_reference_data,
)
from litsynth.bibliometrics.labels import LabelFormatter
from litsynth.bibliometrics.main_path import (
    calculate_splc_and_find_main_paths,
    create_internal_citation_dag,
)
from litsynth.bibliometrics.networks import (
    build_analyzed_network,
    build_cocitation_node_table,
    build_network_matrix,
    build_node_table,
)
from litsynth.bibliometrics.themes import extract_cluster_themes
from litsynth.ingestion.paper_ids import numbered_papers
from litsynth.paths import OUTPUTS_DIR
from litsynth.visualization.bibliometric_plots import (
    export_cluster_profile,
    plot_and_export_network,
    plot_bridge_papers,
    plot_cluster_profile,
    plot_main_path_corridor,
    plot_main_path_timeline,
)

log = logging.getLogger(__name__)


def bibliometric_run_id(corpus_csv: Path, source_config: Path, cfg: BibliometricsConfig) -> str:
    """12-character digest of the corpus bytes, the source-format YAML bytes (it maps the
    columns to Paper fields) and the validated configuration."""
    digest = hashlib.sha256(corpus_csv.read_bytes())
    digest.update(source_config.read_bytes())
    digest.update(cfg.model_dump_json().encode("utf-8"))
    return digest.hexdigest()[:12]


def run_network_analysis(edges_df: pd.DataFrame, nodes_df: pd.DataFrame, out_dir: Path,
                         suffix: str, period_label: str, cfg: BibliometricsConfig,
                         fmt: LabelFormatter, *,
                         network_name: str = "Bibliographic Coupling Network",
                         method: str = "bibliographic_coupling", titles_truncated: bool = False,
                         min_weight: int = 5, min_node_degree: int = 4,
                         weight_label: str = "shared references", label_by_node_id: bool = True,
                         node_index_csv: bool = True):
    """Filter and cluster one network, then write its map, bridging papers and cluster profile.

    Returns ``(graph, node_labels, themes, node_index)``, all None when the filtered
    network is empty.
    """
    G = build_analyzed_network(edges_df, nodes_df, cfg, min_weight=min_weight,
                               min_node_degree=min_node_degree)
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        log.info("%s %s is empty after filtering.", network_name, period_label)
        return None, None, None, None

    # Paper networks are labelled by paper_id; co-citation nodes (cited works without
    # an id) by their rank in weighted degree.
    if label_by_node_id:
        node_labels = {n: str(n) for n in G.nodes()}
    else:
        nodes_sorted = sorted(G.nodes(), key=lambda n: (G.nodes[n].get("weighted_degree", 0), n),
                              reverse=True)
        node_labels = {n: str(i + 1) for i, n in enumerate(nodes_sorted)}

    # Themes are computed once and passed to every figure and table.
    themes = extract_cluster_themes(G, fmt, cfg.themes)

    def out(name: str) -> str:
        return str(out_dir / name)

    node_index = plot_and_export_network(
        G, out(f"{method}_network{suffix}.png"),
        out(f"{method}_node_index{suffix}.csv") if node_index_csv else None, node_labels,
        fmt=fmt, period_label=period_label, network_name=network_name,
        titles_truncated=titles_truncated, themes=themes, cfg=cfg,
        min_weight=min_weight, min_node_degree=min_node_degree, weight_label=weight_label,
        paper_network=label_by_node_id,
    )
    plot_bridge_papers(G, out(f"{method}_bridging_papers{suffix}.png"), node_labels, fmt=fmt,
                       period_label=period_label, network_name=network_name, themes=themes)
    export_cluster_profile(G, out(f"{method}_cluster_profile{suffix}.csv"), themes=themes, fmt=fmt)
    plot_cluster_profile(G, out(f"{method}_cluster_profile{suffix}.png"), themes=themes, fmt=fmt,
                         period_label=period_label, network_name=network_name)
    return G, node_labels, themes, node_index


def run_periods(corpus: pd.DataFrame, cfg: BibliometricsConfig, out_dir: Path) -> LabelFormatter:
    """Run every configured period on ``corpus`` (the frame of ``papers_to_frame``),
    writing to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = LabelFormatter(overrides=cfg.label_overrides, title_max_len=cfg.title_max_len)

    raw_df = deduplicate_records(corpus)
    raw_df["year"] = pd.to_numeric(raw_df["year"], errors="coerce")
    raw_df["citations"] = pd.to_numeric(raw_df["citations"], errors="coerce").fillna(0)

    node_indices: dict[str, list[pd.DataFrame]] = defaultdict(list)

    for period in cfg.time_periods:
        start_year, end_year = period.start, period.end
        log.info("=" * 60)
        log.info("PERIOD %d-%d", start_year, end_year)
        period_df = raw_df[(raw_df["year"] >= start_year)
                           & (raw_df["year"] <= end_year)].copy()
        if period_df.empty:
            log.info("No papers in %d-%d; skipping.", start_year, end_year)
            continue
        log.info("Papers in this period: %d", len(period_df))

        suffix = f"_{start_year}_{end_year}"
        period_label = f"({start_year} - {end_year})"
        period_label_short = f"{start_year}-{end_year}"

        working_df, exploded_refs, stats = prepare_reference_data(period_df, cfg)
        parsed_share = stats["native_keys"] / max(stats["total_refs"], 1)
        log.info("Reference parsing: %d of %d resolved (%.1f%%), %d discarded, "
                 "%d papers without usable refs", stats["native_keys"], stats["total_refs"],
                 100 * parsed_share, stats["discarded_refs"], stats["papers_without_refs"])
        if cfg.enable_dedup and stats.get("keys_before_dedup"):
            log.info("Co-citation dedup: %d unique keys -> %d after fuzzy merge",
                     stats["keys_before_dedup"], stats["keys_after_dedup"])

        # --- bibliographic coupling -------------------------------------------
        edges_df = build_network_matrix(exploded_refs, mode="coupling", cfg=cfg)
        nodes_df = build_node_table(working_df)
        log.info("Coupling network: %d edges before filtering (min shared refs %d, "
                 "min degree %d)", len(edges_df), period.min_shared_refs, period.min_node_degree)
        G, node_labels, coupling_themes, coupling_index = run_network_analysis(
            edges_df, nodes_df, out_dir, suffix, period_label, cfg, fmt,
            min_weight=period.min_shared_refs, min_node_degree=period.min_node_degree,
            node_index_csv=False)
        if G is None:
            continue
        node_indices["bibliographic_coupling"].append(
            coupling_index.assign(Period=period_label_short))

        # --- co-citation ---------------------------------------------------------
        cocit_edges_df = build_network_matrix(exploded_refs, mode="cocitation", cfg=cfg)
        if cocit_edges_df.empty:
            log.info("No co-citation edges in %d-%d.", start_year, end_year)
        else:
            *_, cocit_index = run_network_analysis(
                cocit_edges_df, build_cocitation_node_table(exploded_refs), out_dir, suffix,
                period_label, cfg, fmt,
                network_name="Co-Citation Network", method="cocitation",
                titles_truncated=True,  # reference titles were cut to cfg.title_max_len
                min_weight=period.min_cocitations, min_node_degree=period.min_cocit_node_degree,
                weight_label="co-citations", label_by_node_id=False, node_index_csv=False,
            )
            if cocit_index is not None:
                node_indices["cocitation"].append(cocit_index.assign(Period=period_label_short))

        # --- main path analysis (traversal weight: Search Path Link Count) ------
        dag = create_internal_citation_dag(working_df, period_df, G, cfg)
        dag, global_path, cluster_paths = calculate_splc_and_find_main_paths(dag)
        if dag.number_of_nodes() == 0:
            log.info("No internal citations in %d-%d; skipping main path analysis.",
                     start_year, end_year)
        else:
            plot_main_path_timeline(dag, global_path, cluster_paths, G,
                                    str(out_dir / f"main_path{suffix}.png"),
                                    period_label, node_labels, themes=coupling_themes)
            plot_main_path_corridor(dag, global_path, str(out_dir / f"main_path_corridor{suffix}.png"),
                                    period_label, node_labels, themes=coupling_themes)

    for method, frames in node_indices.items():
        merged = pd.concat(frames, ignore_index=True)
        merged = merged[["Period"] + [c for c in merged.columns if c != "Period"]]
        merged.to_csv(out_dir / f"{method}_node_index.csv", index=False)
        log.info("Node index %s: %d rows over %d periods", method, len(merged),
                 merged["Period"].nunique())

    unmatched = fmt.unmatched()
    if unmatched:
        log.warning("Label overrides without a match (check the spelling): %s",
                    ", ".join(repr(old) for old in unmatched))
    return fmt


def run_bibliometrics(dataset: str, *, config_path: Path | None = None,
                      out_dir: Path | None = None) -> Path:
    """Run the bibliometric analysis of a registered dataset and return its output directory."""
    from litsynth.datasets import get_dataset

    ds = get_dataset(dataset)
    cfg = load_bibliometrics_config(config_path or default_config_path(ds.name))
    bib_id = bibliometric_run_id(ds.data, ds.source_config, cfg)
    out_dir = out_dir or OUTPUTS_DIR / "bibliometrics" / f"{ds.name}_{bib_id}"
    log.info("Bibliometrics: dataset=%s bib_id=%s -> %s", ds.name, bib_id, out_dir)

    papers = numbered_papers(ds.make_loader(), ds.data)
    run_periods(papers_to_frame(papers, cfg), cfg, out_dir)

    (out_dir / "run_metadata.json").write_text(json.dumps({
        "dataset": ds.name,
        "bib_id": bib_id,
        "corpus": str(ds.data.name),
        "corpus_sha256": hashlib.sha256(ds.data.read_bytes()).hexdigest(),
        "source_config": str(ds.source_config.name),
        "config": cfg.model_dump(mode="json"),
        "networkx": nx.__version__,
        "pandas": pd.__version__,
    }, indent=2))
    return out_dir
