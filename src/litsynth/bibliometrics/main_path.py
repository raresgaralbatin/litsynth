"""Main path analysis: internal citation DAG, cycle condensation, Search Path Link Count
(SPLC) weights, global and per-cluster main paths, and the near-optimal path corridor."""

from __future__ import annotations

import logging
from collections import defaultdict

import networkx as nx
import pandas as pd

from litsynth.bibliometrics.config import BibliometricsConfig
from litsynth.bibliometrics.networks import deterministic_subgraph
from litsynth.bibliometrics.text import normalize_author, title_fingerprint

log = logging.getLogger(__name__)


def create_internal_citation_dag(working_df: pd.DataFrame, raw_df: pd.DataFrame,
                                 coupling_graph: nx.Graph, cfg: BibliometricsConfig) -> nx.DiGraph:
    """Build the directed citation graph among ALL papers of the period"""
    G = nx.DiGraph()

    # Index ALL period papers: (surname, year) -> [(pid, title), ...]
    target_index = defaultdict(list)
    for _, row in raw_df.iterrows():
        pid = str(row["paper_id"])

        author_norm = normalize_author(str(row.get(cfg.author_col, "")).split(";")[0])
        last_name = author_norm.split("|")[0] if author_norm else "anonymous"
        year = str(row.get(cfg.year_col, ""))[:4]
        title = title_fingerprint(str(row.get(cfg.title_col, "")), 30)

        # Index the paper under a band of years, so an online-first/issue-year mismatch
        # does not silently drop a real citation.
        for delta in range(-cfg.citation_year_tolerance, cfg.citation_year_tolerance + 1):
            index_year = str(int(year) + delta) if year.isdigit() else year
            target_index[(last_name, index_year)].append((pid, title))

        cluster_id = coupling_graph.nodes[pid].get("cluster", -1) if pid in coupling_graph else -1
        G.add_node(pid, year=int(year) if year.isdigit() else 2000, cluster=cluster_id)

    # Resolve the citing papers' reference keys against the index
    for _, row in working_df.iterrows():
        citing_pid = str(row["paper_id"])
        if citing_pid not in G: continue
        citing_year = G.nodes[citing_pid].get("year", 2000)

        # ref_keys_raw = the uncanonicalised keys (see prepare_reference_data): the fuzzy
        # dedup rewrites year and title, i.e. exactly what is matched below.
        for ref_key in row.get("ref_keys_raw", row.get("ref_keys", set())):
            ref_author, ref_year, ref_title = ref_key.split("|", 2)
            ref_last_name = ref_author.split()[0]
            ref_title = title_fingerprint(ref_title)

            for cited_pid, cited_title in target_index.get((ref_last_name, ref_year), []):
                if cited_pid == citing_pid: continue

                # Compare title fingerprints
                if (ref_title.startswith(cited_title) or cited_title.startswith(ref_title)
                        or cited_title in ref_title):
                    # keep backward and same-year references; forward-in-time citations are impossible and dropped
                    if G.nodes[cited_pid].get("year", 2000) <= citing_year:
                        G.add_edge(cited_pid, citing_pid)

    return _condense_citation_cycles(G)


def _condense_citation_cycles(G: nx.DiGraph) -> nx.DiGraph:
    """Shrink every citation cycle to a single node. Returns G unchanged when it is already acyclic."""
    if nx.is_directed_acyclic_graph(G):
        return G

    C = nx.condensation(G)                    # DAG over strongly connected components
    rep, n_cycles, n_merged = {}, 0, 0
    for scc_id, data in C.nodes(data=True):
        members = sorted(data["members"], key=lambda n: (G.nodes[n].get("year", 0), n))
        rep[scc_id] = members[0]
        if len(members) > 1:
            data["members"] = members         # keep the full cycle, deterministic order
            n_cycles += 1
            n_merged += len(members)
        else:
            del data["members"]
    DAG = nx.relabel_nodes(C, rep)
    for n in DAG.nodes():
        DAG.nodes[n].update(G.nodes[n])       # year + cluster of the representative
    log.info(f"Citation cycles: shrank {n_cycles} cycle(s) covering {n_merged} papers into "
          f"single nodes (kept the earliest paper of each).")
    return DAG


def compute_splc(D: nx.DiGraph) -> None:
    """Write each edge's Search Path Link Count into D.edges[u, v]["splc"], in place.
    SPLC counts how many knowledge-flow routes run through an edge, via a forward and a 
    backward pass over the topological (= chronological) order"""

    topo_order = list(nx.topological_sort(D))
    S_minus = {}                                # routes from any origin into n
    for n in topo_order:
        S_minus[n] = 1 + sum(S_minus[p] for p in D.predecessors(n))
    S_plus = {}                                 # routes from n out to any sink
    for n in reversed(topo_order):
        succs = list(D.successors(n))
        S_plus[n] = 1 if not succs else sum(S_plus[s] for s in succs)
    for u, v in D.edges():
        D.edges[u, v]["splc"] = S_minus[u] * S_plus[v]


def calculate_splc_and_find_main_paths(DAG: nx.DiGraph):
    """Compute SPLC edge weights (compute_splc) and extract the main path(s)."""

    if DAG.number_of_nodes() == 0 or DAG.number_of_edges() == 0:
        return DAG, [], {}

    # Highest total-SPLC path = longest weighted path

    def extract_path(sub_dag):
        return nx.dag_longest_path(sub_dag, weight="splc", default_weight=0) if sub_dag.number_of_edges() else []

    compute_splc(DAG)
    global_main_path = extract_path(DAG)

    cluster_main_paths = {}
    clusters = sorted(set(nx.get_node_attributes(DAG, "cluster").values()) - {-1})

    for cid in clusters:
        cluster_nodes = [n for n, d in DAG.nodes(data=True) if d.get("cluster") == cid]
        cluster_subgraph = deterministic_subgraph(DAG, cluster_nodes)

        if cluster_subgraph.number_of_edges() > 0:
            compute_splc(cluster_subgraph)
        cluster_main_paths[cid] = extract_path(cluster_subgraph)

    return DAG, global_main_path, cluster_main_paths


def splc_path_bounds(D: nx.DiGraph) -> tuple[dict, dict]:
    """Per node, the best SPLC sum reachable from any source up to it (B) and from it on
    to any sink (F)."""
    topo = list(nx.topological_sort(D))
    B = {n: 0 for n in D}
    for n in topo:
        preds = list(D.predecessors(n))
        if preds:
            B[n] = max(B[p] + D.edges[p, n]["splc"] for p in preds)
    F = {n: 0 for n in D}
    for n in reversed(topo):
        succs = list(D.successors(n))
        if succs:
            F[n] = max(D.edges[n, s]["splc"] + F[s] for s in succs)
    return B, F


def count_optimal_paths(D: nx.DiGraph, B: dict, F: dict, optimum: int) -> int:
    """How many distinct source-to-sink routes reach the optimal SPLC total. """
    n_paths = {n: 1 for n in D}          # routes from n to a sink that achieve F[n]
    for n in reversed(list(nx.topological_sort(D))):
        best_succs = [s for s in D.successors(n) if D.edges[n, s]["splc"] + F[s] == F[n]]
        if best_succs:
            n_paths[n] = sum(n_paths[s] for s in best_succs)
    return sum(n_paths[n] for n in D if D.in_degree(n) == 0 and F[n] == optimum)
