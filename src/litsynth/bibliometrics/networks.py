"""Bibliographic coupling and co-citation networks: sparse incidence matrix products,
raw-count gate + k-core filter, Salton-cosine weights, Leiden communities, centralities."""

from __future__ import annotations

import logging

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from litsynth.bibliometrics.config import BibliometricsConfig

log = logging.getLogger(__name__)


def build_network_matrix(exploded_refs: pd.DataFrame, mode: str = "coupling", *, cfg: BibliometricsConfig) -> pd.DataFrame:
    """Build the weighted edge list"""
    out_cols = ["source", "target", "weight", "weight_raw"]
    if exploded_refs.empty:
        return pd.DataFrame(columns=out_cols)

    # 1. Map unique IDs to integer indices.
    papers = exploded_refs["paper_id"].unique()
    refs = exploded_refs["ref_key"].unique()
    paper_to_idx = {pid: i for i, pid in enumerate(papers)}
    ref_to_idx = {ref: i for i, ref in enumerate(refs)}
    row_indices = exploded_refs["paper_id"].map(paper_to_idx).values
    col_indices = exploded_refs["ref_key"].map(ref_to_idx).values

    # 2. Incidence matrix A (rows=papers, cols=refs); 1 = paper i cites reference j.
    data = np.ones(len(exploded_refs), dtype=int)
    A = sp.csr_matrix((data, (row_indices, col_indices)), shape=(len(papers), len(refs)))

    # 3. Raw co-occurrence counts.
    if mode == "coupling":
        M = A.dot(A.T)                            # paper x paper: shared-reference counts
        idx_to_name = {i: pid for pid, i in paper_to_idx.items()}
    elif mode == "cocitation":
        M = A.T.dot(A)                            # ref x ref: co-citing-paper counts
        idx_to_name = {i: ref for ref, i in ref_to_idx.items()}
    else:
        raise ValueError("mode must be 'coupling' or 'cocitation'.")

    # 4. Node self-count from the diagonal (coupling: reference-list length; co-citation:
    #    citing-paper count) - the denominator of the cosine.
    diag = np.asarray(M.diagonal()).ravel().astype(float)

    # 5. One row per unordered pair; k=1 skips the self-loop diagonal. Off-diagonal explicit zeros cannot occur
    W = sp.triu(M, k=1, format="coo")
    rows, cols, raw_vals = W.row, W.col, W.data

    if cfg.normalize_weights:
        vals = raw_vals.astype(float)
        denom = np.sqrt(diag[rows] * diag[cols])
        weight = np.divide(vals, denom, out=np.zeros_like(vals), where=denom > 0)
    else:
        weight = raw_vals.astype(float)

    edges_df = pd.DataFrame({
        "source": [idx_to_name[i] for i in rows],
        "target": [idx_to_name[i] for i in cols],
        "weight": weight,
        "weight_raw": raw_vals.astype(int),
    })

    # Sort by the raw count: a deterministic, gate-aligned edge order keeps the seeded Leiden partition reproducible.
    return edges_df.sort_values(
        by=["weight_raw", "source", "target"], ascending=[False, True, True]
    ).reset_index(drop=True)


def build_node_table(df: pd.DataFrame, cfg: BibliometricsConfig) -> pd.DataFrame:
    """Consolidate the period's papers with the metadata the plots and exports need."""
    col_map = {cfg.eid_col: "eid", cfg.title_col: "title", cfg.author_col: "authors",
               cfg.doi_col: "doi", cfg.year_col: "year", cfg.source_col: "journal",
               cfg.citations_col: "citations", cfg.abstract_col: "abstract"}
    present = [c for c in col_map if c in df.columns]

    nodes = df[present].rename(columns=col_map).reset_index(drop=True)
    nodes.insert(0, "paper_id", df["paper_id"].astype(str).values)
    nodes["n_refs"] = df["n_ref_keys"].values

    if "eid" in nodes: nodes["eid"] = nodes["eid"].astype("string")
    if "year" in nodes: nodes["year"] = pd.to_numeric(nodes["year"], errors="coerce")
    if "citations" in nodes:
        nodes["citations"] = pd.to_numeric(nodes["citations"], errors="coerce").fillna(0)
    # papers without abstract must contribute nothing to the TF-IDF corpus, not the
    # literal string "nan" as a fake keyword token
    nodes["abstract"] = nodes["abstract"].fillna("") if "abstract" in nodes else ""

    # paper_id is already unique: load_scopus_data raises on duplicate paper_ids and
    # collapses EID duplicates.
    return nodes


def build_cocitation_node_table(exploded_refs: pd.DataFrame) -> pd.DataFrame:
    """Node table for the co-citation network: one node per reference key,
    'citations' = number of papers citing that reference."""
    ref_counts = (exploded_refs["ref_key"].value_counts()
                  .rename_axis("paper_id").reset_index(name="citations"))
    # key format "surname initials|year|title"
    ref_counts[["authors", "year", "title"]] = ref_counts["paper_id"].str.split("|", n=2, expand=True)
    ref_counts["abstract"] = ""   # references have no abstract; themes then use the title only
    return ref_counts


def deterministic_subgraph(G, keep_nodes):
    keep = set(keep_nodes)
    H = type(G)()
    H.add_nodes_from((n, d) for n, d in G.nodes(data=True) if n in keep)
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True) if u in keep and v in keep)
    return H


def detect_communities(G: nx.Graph, resolution: float, seed: int) -> list:
    """Leiden community detection"""
    nodes = list(G.nodes())
    index = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(index[u], index[v]) for u, v in G.edges()])
    g.es["weight"] = [d.get("weight", 1) for _, _, d in G.edges(data=True)]
    partition = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=resolution, seed=seed, n_iterations=-1,
    )
    return [set(nodes[i] for i in community) for community in partition]


def build_analyzed_network(edges_df: pd.DataFrame, nodes_df: pd.DataFrame, cfg: BibliometricsConfig, min_weight: int, min_node_degree: int = 4) -> nx.Graph:

    gate_col = "weight_raw" if "weight_raw" in edges_df.columns else "weight"
    filtered_edges = edges_df[edges_df[gate_col] >= min_weight]
    G = nx.from_pandas_edgelist(filtered_edges, source="source", target="target", edge_attr="weight")

    if G.number_of_nodes() == 0: return G

    # k-core rather than a single degree pass: removing a low-degree node lowers its
    # neighbours' degree, so one pass can leave surviving nodes below the threshold and
    # make the plot's "shown nodes have >= N links" untrue.
    core = nx.core_number(G)
    G = deterministic_subgraph(G, [n for n in G.nodes() if core[n] >= min_node_degree])

    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return G

    node_attrs = nodes_df[nodes_df["paper_id"].isin(G.nodes)].set_index("paper_id").to_dict("index")
    nx.set_node_attributes(G, node_attrs)

    nx.set_node_attributes(G, dict(G.degree(weight="weight")), "weighted_degree")
    # Unweighted betweenness: networkx treats weights as distances, so strong coupling would otherwise count as "far apart".
    nx.set_node_attributes(G, nx.betweenness_centrality(G), "betweenness")

    communities = detect_communities(G, resolution=cfg.resolution, seed=cfg.seed)

    G.graph["modularity"] = nx.community.modularity(G, communities, weight="weight",
                                                    resolution=cfg.resolution)

    cluster_map = {node: cid for cid, comm in enumerate(communities) for node in comm}
    nx.set_node_attributes(G, cluster_map, "cluster")

    return G
