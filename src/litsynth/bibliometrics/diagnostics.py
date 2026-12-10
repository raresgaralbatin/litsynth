"""Empirical threshold selection: sweep candidate thresholds over the unfiltered edge list
and report where the network fragments (run interactively; not part of a pipeline run)."""

from __future__ import annotations

import logging

import networkx as nx
import pandas as pd

from litsynth.bibliometrics.config import BibliometricsConfig
from litsynth.bibliometrics.data import deduplicate_records, prepare_reference_data
from litsynth.bibliometrics.networks import build_network_matrix

log = logging.getLogger(__name__)


def sweep_thresholds(edges_df, weight_grid, min_node_degree=2):
    """For each candidate threshold, the shape of the network it would produce.
    edges_df = unfiltered output of build_network_matrix(..., mode="coupling"/"cocitation").
        nodes / edges = size of the filtered graph
        %_giant       = share of nodes in the largest connected component (keep this above
                        roughly 80-90%, else the map shows disconnected fragments)
        n_comp        = number of connected components (should not explode)
    This mirrors the real filter in build_analyzed_network: the gate is on the raw count,
    then an iterative k-core - so the numbers predict the actual network."""
    gate = "weight_raw" if "weight_raw" in edges_df.columns else "weight"
    rows = []
    for w in weight_grid:
        G = nx.from_pandas_edgelist(edges_df[edges_df[gate] >= w], "source", "target")
        if G.number_of_nodes():
            core = nx.core_number(G)
            G = G.subgraph([n for n in G if core[n] >= min_node_degree])
        n, m = G.number_of_nodes(), G.number_of_edges()
        if n == 0:
            rows.append((w, 0, 0, 0.0, 0)); continue
        comps = list(nx.connected_components(G))
        rows.append((w, n, m, round(100 * len(max(comps, key=len)) / n, 1), len(comps)))
    return pd.DataFrame(rows, columns=["thr", "nodes", "edges", "%_giant", "n_comp"])


def diagnose_thresholds(corpus: pd.DataFrame, cfg: BibliometricsConfig,
                        coupling_grid=(3, 5, 7, 9, 11, 15, 20),
                        cocit_grid=(3, 4, 6, 8, 10, 15), min_node_degree=2):
    """Print the sweep for every time window and both networks. Read min_shared_refs off
    the coupling table and min_cocitations off the co-citation table - a different,
    lower-scaled network that has to be determined separately rather than mirrored. For
    min_node_degree, re-run with 1, 2, 3, 4 and take the smallest value that trims the
    one-to-two-edge fringe without tearing the giant component apart.

    ``corpus`` is the frame of ``litsynth.bibliometrics.data.papers_to_frame``."""
    raw = deduplicate_records(corpus)
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
    for p in cfg.time_periods:
        pdf = raw[(raw["year"] >= p.start) & (raw["year"] <= p.end)].copy()
        _, exploded_refs, _ = prepare_reference_data(pdf, cfg)
        for mode, grid, name in [("coupling", coupling_grid, "min_shared_refs"),
                                 ("cocitation", cocit_grid, "min_cocitations")]:
            edges = build_network_matrix(exploded_refs, mode=mode, cfg=cfg)
            print(f"\n=== {p.start}-{p.end} | {mode} -> {name} | {len(edges)} unfiltered edges ===")
            print(sweep_thresholds(edges, grid, min_node_degree).to_string(index=False))
