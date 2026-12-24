"""Figures and tables of the bibliometric analysis: network maps, bridging papers,
cluster profiles, main-path timelines and corridors."""

from __future__ import annotations

import logging
import textwrap
from collections import defaultdict

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from litsynth.bibliometrics.config import BibliometricsConfig
from litsynth.bibliometrics.labels import LabelFormatter
from litsynth.bibliometrics.main_path import count_optimal_paths, splc_path_bounds
from litsynth.bibliometrics.ordering import platform_stable

log = logging.getLogger(__name__)


def log_minmax(values, lo_out: float, hi_out: float, hi_pct: float = 100.0) -> np.ndarray:
    """Shared rescale behind the visual encodings (node diameter, layout weight): log1p
    compresses the heavy-tailed raw values, then min-max maps them onto [lo_out, hi_out]
    within the current graph."""
    logs = np.log1p(np.maximum(np.asarray(values, dtype=float), 0.0))
    if logs.size == 0:
        return logs
    lo, hi = logs.min(), float(np.percentile(logs, hi_pct))
    span = hi - lo
    frac = np.clip((logs - lo) / span, 0.0, 1.0) if span > 0 else np.full(logs.size, 0.5)
    return lo_out + frac * (hi_out - lo_out)


def node_sizes(graph, d_min: float = 9.0, d_max: float = 46.0, hi_pct: float = 98.0) -> dict:
    """Map each node's citation count to a marker area (matplotlib's node_size unit).
    node_size is an area, so the visible diameter is its square root: spreading the
    DIAMETER over [d_min, d_max] via log_minmax and squaring it back into an area keeps
    heavily and rarely cited papers visibly apart."""
    nodes = list(graph.nodes())
    citations = pd.to_numeric(
        pd.Series([graph.nodes[n].get("citations", 0) for n in nodes]), errors="coerce"
    ).fillna(0.0)
    diameters = log_minmax(citations, d_min, d_max, hi_pct=hi_pct)
    return {n: d * d for n, d in zip(nodes, diameters)}


def draw_halo_labels(G, pos, labels, ax=None, font_size=10, font_color="white",
                     halo="black", halo_width=2.0, zorder=6):
    """Node labels with a contrasting outline, so they stay readable over dark fills and edges."""
    texts = nx.draw_networkx_labels(G, pos, ax=ax, labels=labels, font_size=font_size,
                                    font_color=font_color, font_weight="bold")
    for t in texts.values():
        t.set_zorder(zorder)
        t.set_path_effects([pe.withStroke(linewidth=halo_width, foreground=halo)])
    return texts

CLUSTER_BAND_ALPHA = 0.16


def cluster_colors(graph) -> dict:
    """Stable cluster -> colour mapping (tab20), shared across all plots and exports."""
    unique_clusters = sorted({graph.nodes[n].get("cluster", 0) for n in graph.nodes()} - {-1})
    cmap = plt.colormaps["tab20"]
    return {cid: cmap(i % 20) for i, cid in enumerate(unique_clusters)}


def _label_color_for(rgba) -> str:
    """Dark text on light nodes, white text on dark nodes."""
    r, g, b = rgba[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.65 else "#1f1f1f"


def plot_and_export_network(H: nx.Graph, plot_path: str, mapping_csv_path: str, node_labels: dict,
                            *, fmt: LabelFormatter, period_label: str = "", network_name: str = "Bibliographic Coupling Network",
                            titles_truncated: bool = False, themes: dict = None, cfg: BibliometricsConfig,
                            min_weight: int = 5, min_node_degree: int = 4,
                            weight_label: str = "shared references", paper_network: bool = True):
    if H.number_of_nodes() == 0:
        log.info("Network is empty. Skipping plot & export.")
        return None

    plt.figure(figsize=(40, 20))
    edges = list(H.edges(data=True))
    edge_weights = [float(d.get("weight", 1.0)) for _, _, d in edges]
    for (u, v, _), lw in zip(edges, log_minmax(edge_weights, 2.0, 60.0)):
        H[u][v]["layout_weight"] = lw
    
    pos = nx.spring_layout(H, weight="layout_weight", seed=cfg.seed, k=5, iterations=800)

    cluster_color_map = cluster_colors(H)

    cluster_nodes = defaultdict(list)
    for n in H.nodes():
        cid = H.nodes[n].get("cluster", -1)
        if cid != -1:
            cluster_nodes[cid].append((n, H.nodes[n].get("weighted_degree", 0)))
    for cid in cluster_nodes:
        cluster_nodes[cid].sort(key=lambda x: (x[1], x[0]), reverse=True)

    # the 10 strongest clusters, with their 3 most central papers each
    top_clusters_cids = sorted(cluster_nodes, key=lambda cid: cluster_nodes[cid][0][1], reverse=True)[:10]
    top_nodes = [n for cid in top_clusters_cids for n, _deg in cluster_nodes[cid][:3]]
    top_nodes_set = set(top_nodes)
    regular_nodes = [n for n in H.nodes() if n not in top_nodes_set]

    # Intra-cluster edges in the (pale) cluster colour show cohesion, inter-cluster edges in gray show the bridges.
    intra_edges, intra_colors = [], []
    inter_edges = []
    for u, v, _ in edges:
        cu, cv = H.nodes[u].get("cluster", -1), H.nodes[v].get("cluster", -1)
        if cu == cv and cu in cluster_color_map:
            intra_edges.append((u, v)); intra_colors.append(cluster_color_map[cu])
        else:
            inter_edges.append((u, v))

    if inter_edges:
        nx.draw_networkx_edges(H, pos, edgelist=inter_edges, width=0.6, alpha=0.08, edge_color="#777777")
    if intra_edges:
        nx.draw_networkx_edges(H, pos, edgelist=intra_edges, width=0.6, alpha=0.18, edge_color=intra_colors)

    sizes = node_sizes(H)

    # Depth by centrality: matplotlib paints the points of one PathCollection in array order, 
    # so drawing all nodes in a single collection sorted by weighted degree gives a smooth front-to-back gradient
    size_floor = float(np.percentile(list(sizes.values()), 75))

    ordered_nodes = sorted(H.nodes(), key=lambda n: (H.nodes[n].get("weighted_degree", 0), n))
    z_sizes, z_fills, z_edges, z_lws = [], [], [], []
    for n in ordered_nodes:
        cid = H.nodes[n].get("cluster", 0)
        z_fills.append(cluster_color_map[cid])
        if n in top_nodes_set:
            z_sizes.append(max(sizes[n], size_floor))
            z_edges.append((0.0, 0.0, 0.0, 1.0))       # black ring = most central papers
            z_lws.append(2.5)
        else:
            z_sizes.append(sizes[n])
            z_edges.append((1.0, 1.0, 1.0, 0.85))      # white ring
            z_lws.append(0.5)

    if ordered_nodes:
        node_collection = nx.draw_networkx_nodes(
            H, pos, nodelist=ordered_nodes, node_size=z_sizes,
            node_color=np.array(z_fills), edgecolors=np.array(z_edges), linewidths=z_lws
        )
        
        node_collection.set_zorder(2)

    # Regular labels: match the font colour to the node-colour brightness
    label_groups = defaultdict(dict)
    for n in regular_nodes:
        color = _label_color_for(cluster_color_map[H.nodes[n].get("cluster", 0)])
        label_groups[color][n] = node_labels[n]
    for font_color, labels in label_groups.items():
        nx.draw_networkx_labels(H, pos, labels=labels, font_size=5, font_color=font_color, font_weight="bold")

    # Central-paper labels: larger, dark halo, on top
    draw_halo_labels(H, pos, {n: node_labels[n] for n in top_nodes}, font_size=10,
                     font_color="white", halo="black", halo_width=2.0, zorder=6)

    mapping_data = []
    for n in sorted(H.nodes(), key=lambda n: int(node_labels[n])):   # export in ID order
        data = H.nodes[n]
        year = pd.to_numeric(data.get("year"), errors="coerce")
        reference = f"{fmt.citation(data)}: {fmt.title(data.get('title', n), truncated=titles_truncated, max_len=cfg.title_max_len)}"
        if paper_network:
            row = {"Paper_ID": int(node_labels[n]), "EID": str(data.get("eid", "")), "Reference": reference}
        else:
            row = {"Map_ID": node_labels[n], "Reference": reference, "Reference_Key": n}
        row.update({
            "Authors": str(data.get("authors", "N/A")),
            "Year": int(year) if pd.notna(year) else "",
            "Title": str(data.get("title", n)),
            "Cluster_ID": data.get("cluster", -1),
            "Weighted_Degree": data.get("weighted_degree", 0),
            "Citations": data.get("citations", 0),
            "Betweenness": data.get("betweenness", 0)
        })
        mapping_data.append(row)

    mapping_df = pd.DataFrame(mapping_data)

    if mapping_csv_path:
        mapping_df.to_csv(mapping_csv_path, index=False)

    cluster_themes = themes

    legend_handles = []
    for cid in sorted(top_clusters_cids):
        paper_lines = []
        for n, _deg in cluster_nodes[cid][:3]:
            data = H.nodes[n]
            title = fmt.title(data.get("title", n), truncated=titles_truncated, max_len=cfg.title_max_len)
            full_text = f"[{node_labels[n]}] {fmt.citation(data)}: {title}"
            paper_lines.append(textwrap.fill(full_text, width=95, subsequent_indent="      "))

        legend_label = (f"Cluster {cid} | {cluster_themes.get(cid, 'Unknown Theme')} | "
                        f"{len(cluster_nodes[cid])} papers\n" + "\n".join(paper_lines) + "\n")
        legend_handles.append(plt.Line2D([], [], marker="o", ls="", color=cluster_color_map[cid],
                                         markersize=12, label=legend_label))

    node_word = "co-cited references" if "Co-Citation" in network_name else "publications"
    plt.title(
        f"{network_name} {period_label}\n"
        f"{H.number_of_nodes()} {node_word} | {H.number_of_edges()} links | "
        f"{len(cluster_color_map)} clusters | links require ≥ {min_weight} {weight_label} | "
        f"shown nodes have ≥ {min_node_degree} links | modularity {H.graph.get('modularity', 0):.2f}",
        fontsize=16)
    plt.axis("off")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Standalone legend figure, kept out of the network plot so the graph gets the full canvas.
    fig_legend = plt.figure(figsize=(20, 16))
    fig_legend.legend(
        handles=legend_handles,
        title="Cluster themes (TF-IDF keywords) and their most central papers\n"
              "(node size = citation count | black ring = most central papers | [number] = ID in the mapping table)",
        loc="center", fontsize=11, title_fontsize=13, frameon=True,
        facecolor="white", edgecolor="lightgray", borderpad=1.2, labelspacing=1.2,
    )
    fig_legend.savefig(plot_path.replace(".png", "_legend.png"), dpi=300, bbox_inches="tight")
    plt.close(fig_legend)
    return mapping_df


def plot_bridge_papers(G: nx.Graph, plot_path: str, node_labels: dict, *, fmt: LabelFormatter,
                       period_label: str = "",
                       network_name: str = "Bibliographic Coupling Network", top_n: int = 10,
                       themes: dict = None):
    """Boundary-spanning papers (top betweenness) as diverging bars"""
    if G.number_of_nodes() == 0:
        return
    cluster_color_map = cluster_colors(G)
    if themes is None:
        raise ValueError("themes are required (litsynth.bibliometrics.themes.extract_cluster_themes)")
    clusters = {n: G.nodes[n].get("cluster", -1) for n in G.nodes()}

    bridge_nodes = sorted(G.nodes(), key=lambda n: (G.nodes[n].get("betweenness", 0), n), reverse=True)
    bridge_nodes = [n for n in bridge_nodes if G.nodes[n].get("betweenness", 0) > 0][:top_n]
    if not bridge_nodes:
        return

    fig, ax = plt.subplots(figsize=(13, 0.55 * len(bridge_nodes) + 2.5))
    y_positions = list(range(len(bridge_nodes)))[::-1]      # rank 1 on top
    labels, stat_lines, involved = [], [], set()
    for y, n in zip(y_positions, bridge_nodes):
        own = clusters[n]
        comp = defaultdict(float)
        for nbr in G.neighbors(n):
            comp[clusters[nbr]] += G.edges[n, nbr].get("weight", 1)
        total = sum(comp.values()) or 1.0
        own_share = comp.get(own, 0.0) / total
        ax.barh(y, -own_share, color=cluster_color_map.get(own, "#cfcfcf"), edgecolor="white", linewidth=0.6)
        if own_share > 0:
            involved.add(own)
        left = 0.0
        others = sorted(((c, w) for c, w in comp.items() if c != own),
                        key=lambda cw: (cw[1], cw[0]), reverse=True)
        for cid, w in others:                               # other clusters, to the right
            seg = w / total
            ax.barh(y, seg, left=left, color=cluster_color_map[cid], edgecolor="white", linewidth=0.6)
            left += seg
            involved.add(cid)
        bt = G.nodes[n].get("betweenness", 0)
        stat_lines.append(f"[{node_labels[n]}] betweenness {bt:.3f} | bridges {len(others)} clusters")
        labels.append(f"[{node_labels[n]}] {fmt.citation(G.nodes[n])}")

    ax.axvline(0, color="#333333", lw=1.1, zorder=3)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["100%", "50%", "0", "50%", "100%"], fontsize=9)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    handles = [plt.Line2D([], [], marker="s", ls="", color=cluster_color_map[c],
                          label=f"Cluster {c}: {themes.get(c, '')}") for c in sorted(involved)]
    cluster_legend = None
    if handles:
        cluster_legend = ax.legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                                   frameon=True, title="Clusters")

    ax.set_title(f"Boundary-spanning publications | {network_name} {period_label}\n"
                 f"The {len(bridge_nodes)} papers that most bridge different clusters (ranked by betweenness) | left = links within own cluster, right = links to other clusters | bars coloured by cluster",
                 fontsize=13)
    plt.tight_layout()

    # Second legend block, directly under the cluster colours
    fig.canvas.draw()
    top = 1.0
    if cluster_legend is not None:
        top = cluster_legend.get_window_extent().transformed(ax.transAxes.inverted()).y0 - 0.05
    ax.legend(
        handles=[plt.Line2D([], [], ls="", marker="", label=t) for t in stat_lines],
        fontsize=8, loc="upper left", bbox_to_anchor=(1.01, top), frameon=True,
        title="Bridging measures per publication\n(betweenness centrality | number of bridged clusters)",
        title_fontsize=8, handlelength=0, handletextpad=0, alignment="left",
    )
    if cluster_legend is not None:
        ax.add_artist(cluster_legend)

    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()


def cluster_stats(G: nx.Graph) -> tuple[list, bool]:
    """Per-cluster aggregation shared by export_cluster_profile (CSV) and plot_cluster_profile (figure)"""
    nodes = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index")
    has_journal = "journal" in nodes.columns
    stats = []
    for cid, group in nodes.groupby("cluster"):
        cites = pd.to_numeric(group["citations"], errors="coerce").fillna(0)
        years = pd.to_numeric(group["year"], errors="coerce").dropna()
        reps = (group.assign(_cit=cites)
                .sort_values("_cit", ascending=False, key=platform_stable).head(3))
        journals = group["journal"].dropna().value_counts().head(3).index.tolist() if has_journal else []
        stats.append((cid, group, cites, years, reps, journals))
    return stats, has_journal


def export_cluster_profile(G: nx.Graph, csv_path: str, themes: dict = None, *, fmt: LabelFormatter):
    """Per-cluster breakdown: theme, absolute and relative size, impact, time span, leading outlets and representative (most-cited) papers."""
    if G.number_of_nodes() == 0:
        return
    if themes is None:
        raise ValueError("themes are required (litsynth.bibliometrics.themes.extract_cluster_themes)")
    total = G.number_of_nodes()
    stats, has_journal = cluster_stats(G)

    rows = []
    for cid, group, cites, years, reps, journals in stats:
        row = {
            "Cluster_ID": cid,
            "Theme": themes.get(cid, ""),
            "Size": len(group),
            "Size_Pct": round(100 * len(group) / total, 1),
            "Total_Citations": int(cites.sum()),
            "Median_Citations": round(cites.median(), 1),
            "Mean_Year": round(years.mean(), 1) if not years.empty else "",
            "Year_Range": f"{int(years.min())}-{int(years.max())}" if not years.empty else "",
        }
        if has_journal:
            row["Top_Journals"] = "; ".join(str(j) for j in journals)
        row["Representative_Papers"] = "; ".join(
            f"{fmt.citation(rec)} ({int(rec['_cit'])} citations)" for rec in reps.to_dict("records")
        )
        rows.append(row)

    (pd.DataFrame(rows).sort_values("Size", ascending=False, key=platform_stable)
     .to_csv(csv_path, index=False))


def plot_cluster_profile(G: nx.Graph, plot_path: str, themes: dict = None, *,
                         fmt: LabelFormatter, period_label: str = "", network_name: str = "Bibliographic Coupling Network"):
    """The cluster breakdown as a table-style figure"""
    if G.number_of_nodes() == 0:
        return
    if themes is None:
        raise ValueError("themes are required (litsynth.bibliometrics.themes.extract_cluster_themes)")
    color_map = cluster_colors(G)
    total = G.number_of_nodes()
    stats, has_journal = cluster_stats(G)

    records = []
    for cid, group, cites, years, reps, journals in stats:
        records.append({
            "cid": cid,
            "theme": f"Cluster {cid}: {themes.get(cid, 'Theme')}",
            "size": f"{len(group)}\n({100 * len(group) / total:.0f}%)",
            "impact": f"{int(cites.sum())} total\nMedian {cites.median():.0f}/paper",
            "era": (f"{int(years.min())}–{int(years.max())}\nØ {years.mean():.0f}") if not years.empty else "",
            "journals": "\n".join(str(j) for j in journals),
            "reps": "\n".join(f"{fmt.citation(r)} ({int(r['_cit'])})" for r in reps.to_dict("records")),
            "n": len(group),
        })
    records.sort(key=lambda r: r["n"], reverse=True)

    if has_journal:
        cols = [("Cluster (TF-IDF theme)", "theme", 0.032, 22),
                ("Papers", "size", 0.21, 9),
                ("Impact", "impact", 0.29, 12),
                ("Era", "era", 0.39, 9),
                ("Top journals", "journals", 0.48, 26),
                ("Representative papers (most cited)", "reps", 0.70, 42)]
    else:
        cols = [("Cluster (TF-IDF theme)", "theme", 0.032, 24),
                ("Refs", "size", 0.22, 9),
                ("Co-citations", "impact", 0.31, 12),
                ("Era", "era", 0.42, 9),
                ("Representative references (most co-cited)", "reps", 0.52, 60)]

    def wrap(text, width):
        lines = []
        for part in str(text).split("\n"):
            lines.extend(textwrap.wrap(part, width) or [""])
        return lines

    laid_out = []
    for r in records:
        cells_w = {key: wrap(r[key], w) for _, key, _, w in cols}
        laid_out.append((r, cells_w, max(len(c) for c in cells_w.values())))

    ROW_PAD = 0.7
    total_units = 4.0 + sum(nl + ROW_PAD for _, _, nl in laid_out) 

    fig, ax = plt.subplots(figsize=(22, total_units * 0.27 + 0.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, total_units)
    ax.axis("off")

    y = total_units - 0.7
    ax.text(0.005, y, f"Cluster profile | {network_name} {period_label}",
            fontsize=16, fontweight="bold", va="top")
    y -= 1.6
    for header, _key, x, _w in cols:
        ax.text(x, y, header, fontsize=11.5, fontweight="bold", color="#222222", va="top")
    y -= 1.0
    ax.plot([0, 1], [y, y], color="#999999", lw=1.0)
    y -= 0.7

    for (r, cells_w, nl) in laid_out:
        row_h = nl + ROW_PAD
        ax.axhspan(y - row_h + ROW_PAD * 0.6, y + 0.25, color=color_map[r["cid"]], alpha=CLUSTER_BAND_ALPHA, zorder=0)
        ax.plot(0.012, y - 0.35, marker="s", markersize=20, color=color_map[r["cid"]],
                markeredgecolor="white", markeredgewidth=0.8, clip_on=False, zorder=2)
        for _header, key, x, _w in cols:
            ax.text(x, y, "\n".join(cells_w[key]), fontsize=9.5, va="top", linespacing=1.25)
        y -= row_h

    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_main_path_timeline(DAG, global_path, cluster_paths, coupling_graph, plot_path,
                            period_label, node_labels, themes: dict = None):
    if DAG.number_of_nodes() == 0:
        return

    fig, ax = plt.subplots(figsize=(26, 16))

    NO_CLUSTER, GRAY = -1, "#a6a6a6"
    cluster_color_map = cluster_colors(DAG)
    cluster_color_map[NO_CLUSTER] = GRAY
    cluster_themes = themes

    global_path_set = set(global_path)
    cluster_path_nodes = {n for path in cluster_paths.values() for n in path}
    central_nodes_set = global_path_set | cluster_path_nodes
    if not central_nodes_set:
        log.info("No main path found. Skipping main-path plot.")
        plt.close(fig)
        return
    visible_nodes = [n for n in DAG.nodes() if n in central_nodes_set]

    Y_SPACING = 2.5               # vertical distance between two cluster rows
    NODE_VERTICAL_SPACING = 1.3   # gap between path nodes sharing a (year, cluster) bin

    node_years = {DAG.nodes[n].get("year", 2000) for n in visible_nodes}
    unique_years = list(range(min(node_years), max(node_years) + 1))
    unique_clusters = sorted({DAG.nodes[n].get("cluster", NO_CLUSTER) for n in visible_nodes})

    # subtle background band per cluster row, to ease node-to-cluster reading
    for cid in unique_clusters:
        ax.axhspan(cid * Y_SPACING - Y_SPACING / 2, cid * Y_SPACING + Y_SPACING / 2,
                   color=cluster_color_map[cid], alpha=CLUSTER_BAND_ALPHA, zorder=0)

    grid_groups = defaultdict(list)
    for n in visible_nodes:
        grid_groups[(DAG.nodes[n].get("year", 2000), DAG.nodes[n].get("cluster", NO_CLUSTER))].append(n)

    # Spread each (year, cluster) bin evenly around its row's centre line
    pos = {}
    for (year, cid), nodes_in_bin in grid_groups.items():
        nodes_in_bin.sort()
        spread = min((len(nodes_in_bin) - 1) * NODE_VERTICAL_SPACING, Y_SPACING * 0.9)
        for n, dy in zip(nodes_in_bin, np.linspace(-spread / 2, spread / 2, len(nodes_in_bin))):
            pos[n] = (year, cid * Y_SPACING + dy)

    # faint context edges: the remaining internal citations among the shown papers
    context_edges = [(u, v) for u, v in DAG.edges()
                     if u in central_nodes_set and v in central_nodes_set]
    if context_edges:
        nx.draw_networkx_edges(DAG, pos, ax=ax, edgelist=context_edges, alpha=0.08,
                               edge_color="gray", arrows=False)

    # Cluster main paths
    for cid, path in cluster_paths.items():
        if len(path) < 2: continue
        nx.draw_networkx_edges(
            DAG, pos, ax=ax, edgelist=list(zip(path[:-1], path[1:])),
            edge_color=[cluster_color_map[cid]],
            width=3.0, alpha=0.7, arrows=True, arrowsize=15
        )
        path_nodes_only = [n for n in path if n not in global_path_set]
        if path_nodes_only:
            nx.draw_networkx_nodes(
                DAG, pos, ax=ax, nodelist=path_nodes_only,
                node_color=[cluster_color_map[cid]] * len(path_nodes_only),
                node_size=600, alpha=1.0, edgecolors="white", linewidths=1.0
            )

    # Global main path
    if len(global_path) >= 2:
        nx.draw_networkx_edges(
            DAG, pos, ax=ax, edgelist=list(zip(global_path[:-1], global_path[1:])),
            edge_color="#111111", width=5.0, alpha=1.0, arrows=True, arrowsize=22
        )
        nx.draw_networkx_nodes(
            DAG, pos, ax=ax, nodelist=global_path,
            node_color=[cluster_color_map[DAG.nodes[n]["cluster"]] for n in global_path],
            node_size=1000, alpha=1.0, edgecolors="black", linewidths=2.5
        )

    # Labels: the same IDs as in the coupling plot.
    central_labels = {n: node_labels.get(n, str(n)) for n in visible_nodes}
    if central_labels:
        draw_halo_labels(DAG, pos, central_labels, ax=ax, font_size=12, font_color="black",
                         halo="white", halo_width=2.5, zorder=7)

    ax.set_axis_on()
    ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)

    y_labels = ["No cluster\n(below the coupling-network thresholds)" if cid == NO_CLUSTER
                else f"Cluster {cid}\n({cluster_themes.get(cid, 'Unknown theme')})"
                for cid in unique_clusters]
    ax.set_yticks([cid * Y_SPACING for cid in unique_clusters])
    ax.set_yticklabels(y_labels, fontsize=12)
    
    ax.set_ylim(min(unique_clusters) * Y_SPACING - Y_SPACING / 2,
                max(unique_clusters) * Y_SPACING + Y_SPACING / 2)

    if unique_years:
        ax.set_xticks(unique_years)
        ax.set_xticklabels([str(year) for year in unique_years], fontsize=12, rotation=45)
        ax.set_xlim(min(unique_years) - 1, max(unique_years) + 1)

    ax.grid(True, axis="both", linestyle="--", alpha=0.4)
    ax.set_title(f"Main Path Analysis {period_label}\n"
                 "Global main path (maximum Search Path Link Count, black) and each cluster's own main path (in colour) | gray = papers outside the coupling network | only papers on a main path are shown | numbers match the IDs in the coupling network",
                 fontsize=20)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()


def resolve_collinear_positions(pos: dict, edges, nodes, min_gap: float = 0.42,
                                max_offset: float = 1.0) -> dict:
    """Nudge papers that would come to lie ON a drawn edge between two other papers."""
    pos = dict(pos)
    base = {n: pos[n][1] for n in nodes}

    for _pass in range(12):
        moved = False
        for u, v in sorted(edges, key=lambda e: (str(e[0]), str(e[1]))):
            (x1, y1), (x2, y2) = pos[u], pos[v]
            if x1 == x2:
                continue
            for n in sorted(nodes, key=str):
                if n in (u, v):
                    continue
                x0, y0 = pos[n]
                if not (min(x1, x2) < x0 < max(x1, x2)):
                    continue
                y_edge = y1 + (y2 - y1) * (x0 - x1) / (x2 - x1)
                if abs(y0 - y_edge) >= min_gap:
                    continue
                shifted = y_edge + min_gap * (1.0 if y0 >= y_edge else -1.0)
                # stay inside the node's own cluster row
                shifted = min(max(shifted, base[n] - max_offset), base[n] + max_offset)
                if shifted != y0:
                    pos[n] = (x0, shifted)
                    moved = True
        if not moved:
            break
    return pos


def plot_main_path_corridor(DAG, global_path, plot_path, period_label, node_labels,
                            themes: dict = None, tol: float = 0.05):
    """The main path together with its alternatives: rather than a single route"""

    if DAG.number_of_edges() == 0 or len(global_path) < 2:
        return

    B, F = splc_path_bounds(DAG)
    optimum = max(B[n] + F[n] for n in DAG)
    n_tied_paths = count_optimal_paths(DAG, B, F, optimum)

    def route_total(u, v):
        return B[u] + DAG.edges[u, v]["splc"] + F[v]

    threshold = (1 - tol) * optimum
    corridor = [(u, v) for u, v in DAG.edges() if route_total(u, v) >= threshold]
    tied = {(u, v) for u, v in corridor if route_total(u, v) == optimum}
    path_edges = list(zip(global_path[:-1], global_path[1:]))
    nodes = sorted({n for edge in corridor for n in edge} | set(global_path),
                   key=lambda n: (DAG.nodes[n].get("year", 2000), str(n)))
    if not nodes:
        return

    NO_CLUSTER, GRAY, Y_SPACING = -1, "#a6a6a6", 2.5
    cluster_color_map = cluster_colors(DAG)
    cluster_color_map[NO_CLUSTER] = GRAY
    cluster_themes = themes if themes is not None else {}

    node_years = {DAG.nodes[n].get("year", 2000) for n in nodes}
    years = list(range(min(node_years), max(node_years) + 1))
    clusters = sorted({DAG.nodes[n].get("cluster", NO_CLUSTER) for n in nodes})
    
    row = {cid: i for i, cid in enumerate(clusters)}

    fig, ax = plt.subplots(figsize=(24, 1.3 * len(clusters) + 3.5))
    for cid in clusters:
        ax.axhspan(row[cid] * Y_SPACING - Y_SPACING / 2, row[cid] * Y_SPACING + Y_SPACING / 2,
                   color=cluster_color_map[cid], alpha=CLUSTER_BAND_ALPHA, zorder=0)

    bins = defaultdict(list)
    for n in nodes:
        bins[(DAG.nodes[n].get("year", 2000), DAG.nodes[n].get("cluster", NO_CLUSTER))].append(n)
    pos = {}
    for (year, cid), group in bins.items():
        group.sort()
        spread = min((len(group) - 1) * 0.62, Y_SPACING * 0.82)
        for n, dy in zip(group, np.linspace(-spread / 2, spread / 2, len(group))):
            pos[n] = (year, row[cid] * Y_SPACING + dy)

    pos = resolve_collinear_positions(pos, set(corridor) | set(path_edges), nodes)

    path_edge_set = set(path_edges)
    layers = [
        ([edge for edge in corridor if edge not in tied], "#8fa9c4", 1.4, 0.75, 11),
        ([edge for edge in tied if edge not in path_edge_set], "#1f4e79", 3.2, 0.95, 16),
        (path_edges, "#111111", 5.5, 1.0, 22),
    ]
    for edgelist, color, width, alpha, arrowsize in layers:
        if edgelist:
            nx.draw_networkx_edges(DAG, pos, ax=ax, edgelist=edgelist, edge_color=color,
                                   width=width, alpha=alpha, arrows=True,
                                   arrowsize=arrowsize, node_size=430)

    tied_nodes = {n for edge in tied for n in edge}
    path_nodes = set(global_path)
    nx.draw_networkx_nodes(
        DAG, pos, ax=ax, nodelist=nodes,
        node_color=[cluster_color_map[DAG.nodes[n].get("cluster", NO_CLUSTER)] for n in nodes],
        edgecolors=["black" if n in path_nodes else ("#1f4e79" if n in tied_nodes else "white")
                    for n in nodes],
        node_size=[700 if n in path_nodes else (500 if n in tied_nodes else 330) for n in nodes],
        linewidths=[2.5 if n in path_nodes else (2.0 if n in tied_nodes else 0.8) for n in nodes],
    )
    draw_halo_labels(DAG, pos, {n: node_labels.get(n, str(n)) for n in nodes}, ax=ax,
                     font_size=9, font_color="black", halo="white", halo_width=2.5, zorder=7)

    ax.set_axis_on()
    ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)
    ax.set_yticks([row[cid] * Y_SPACING for cid in clusters])
    ax.set_yticklabels(["No cluster\n(below the coupling-network thresholds)" if cid == NO_CLUSTER
                        else f"Cluster {cid}\n({cluster_themes.get(cid, 'Unknown theme')})"
                        for cid in clusters], fontsize=11)
    ax.set_ylim(-Y_SPACING / 2 - 0.1, (len(clusters) - 1) * Y_SPACING + Y_SPACING / 2 + 0.1)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], fontsize=11, rotation=45)
    ax.set_xlim(min(years) - 1, max(years) + 1)
    ax.grid(True, axis="both", linestyle="--", alpha=0.4)

    tie_text = ("dark blue = none, the optimum is reached by a single route" if n_tied_paths <= 1
                else f"dark blue = the {n_tied_paths} routes that reach exactly the same "
                     "Search Path Link Count total")
    ax.set_title(
        f"Main Path Analysis {period_label} | global main path with its alternatives | "
        "traversal weight: Search Path Link Count\n"
        f"black = the route the algorithm reports | {tie_text} | "
        f"light blue = routes within {tol:.0%} of the optimum\n"
        f"where only one line runs, the path is unambiguous | where lines fan out, the choice is a tie-break, not a result",
        fontsize=15)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=170, bbox_inches="tight")
    plt.close()
    log.info(f"Main-path corridor: {len(corridor)} edges / {len(nodes)} papers within {tol:.0%} "
          f"of the optimum; {n_tied_paths} route(s) reach it exactly.")
