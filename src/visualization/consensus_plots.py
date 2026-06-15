"""Visualizations for the cross-method consensus track.

Four figures, all Plotly-based for consistency with the rest of the project:
  - plot_pairwise_ami_heatmap: M × M heatmap of Adjusted Mutual Information
  - plot_dendrogram: hierarchical dendrogram of the consensus partition
  - plot_co_association_heatmap: N × N pairwise agreement, reordered by partition
  - plot_method_to_consensus_sankey: Sankey flow from per-method clusters to consensus
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

Variant = Literal["hard", "soft"]


def plot_pairwise_ami_heatmap(
    pairwise_ami: pd.DataFrame, save_path: Path | None = None
) -> go.Figure:
    """Heatmap of pairwise Adjusted Mutual Information between methods.

    AMI ∈ [0, 1]; 0 = clusterings are independent up to chance, 1 = identical.
    Diagonal is 1.0 by construction.
    """
    fig = go.Figure(data=go.Heatmap(
        z=pairwise_ami.to_numpy(),
        x=list(pairwise_ami.columns),
        y=list(pairwise_ami.index),
        colorscale="Viridis",
        zmin=0.0, zmax=1.0,
        text=pairwise_ami.round(3).to_numpy(),
        texttemplate="%{text}",
        colorbar=dict(title="AMI"),
    ))
    fig.update_layout(
        title="Pairwise Adjusted Mutual Information between methods",
        xaxis_title="Method", yaxis_title="Method",
        width=600, height=550, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved pairwise AMI heatmap to %s", save_path)
    return fig


def plot_dendrogram(
    z: np.ndarray,
    variant: Variant,
    truncate_at: int = 60,
    save_path: Path | None = None,
) -> go.Figure:
    """Hierarchical dendrogram of the consensus partition.

    Plotly's create_dendrogram works on raw data, not pre-computed linkage —
    so we rebuild a small approximation using scipy + matplotlib geometry.
    For large N we truncate to the top `truncate_at` merges.
    """
    from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

    ddata = scipy_dendrogram(z, no_plot=True, truncate_mode="lastp", p=truncate_at)

    # Translate the dendrogram coordinates into Plotly line segments.
    icoord = np.array(ddata["icoord"])
    dcoord = np.array(ddata["dcoord"])

    fig = go.Figure()
    for xs, ys in zip(icoord, dcoord):
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color="#1f77b4", width=1.5),
            showlegend=False, hoverinfo="skip",
        ))

    fig.update_layout(
        title=f"Consensus dendrogram ({variant}) — truncated to last {truncate_at} merges",
        xaxis=dict(title="paper clusters (leaves)", showticklabels=False),
        yaxis=dict(title="merge distance (1 − co-association)"),
        width=1000, height=500, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved %s dendrogram to %s", variant, save_path)
    return fig


def plot_co_association_heatmap(
    a: np.ndarray,
    partition: np.ndarray,
    variant: Variant,
    max_papers: int = 500,
    save_path: Path | None = None,
) -> go.Figure:
    """N × N co-association heatmap, rows/columns reordered by consensus cluster.

    Block-diagonal structure is the visual signal that consensus clusters are
    real. For large corpora we downsample to `max_papers` per cluster (stratified)
    so the heatmap stays legible.
    """
    n = a.shape[0]
    if n > max_papers:
        # Stratified downsample to keep every cluster represented.
        keep = _stratified_sample(partition, max_papers)
        a = a[np.ix_(keep, keep)]
        partition = partition[keep]
        title_note = f" (downsampled to {len(keep)} of {n} papers)"
    else:
        title_note = ""

    order = np.argsort(partition)
    a_sorted = a[np.ix_(order, order)]
    partition_sorted = partition[order]

    fig = go.Figure(data=go.Heatmap(
        z=a_sorted, colorscale="Viridis", zmin=0.0, zmax=1.0,
        colorbar=dict(title="co-association"),
    ))

    # Cluster boundary lines.
    boundaries = np.nonzero(np.diff(partition_sorted) != 0)[0]
    for b in boundaries:
        fig.add_hline(y=b + 0.5, line=dict(color="white", width=0.5))
        fig.add_vline(x=b + 0.5, line=dict(color="white", width=0.5))

    fig.update_layout(
        title=f"Co-association matrix ({variant}){title_note} — reordered by consensus cluster",
        xaxis=dict(title="paper", showticklabels=False),
        yaxis=dict(title="paper", showticklabels=False, autorange="reversed"),
        width=750, height=750, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved %s co-association heatmap to %s", variant, save_path)
    return fig


def plot_method_to_consensus_sankey(
    hard_df: pd.DataFrame,
    methods: list[str],
    consensus_partition: np.ndarray,
    save_path: Path | None = None,
) -> go.Figure:
    """Sankey diagram: per-method cluster IDs → consensus cluster IDs.

    Reveals which method's partition the consensus is "closest" to. A clean
    flow with little crossover means the consensus inherited that method's
    structure; messy flows mean the consensus is genuinely cross-method.
    """
    consensus_col = "consensus_cluster"
    df = hard_df.copy()
    df[consensus_col] = consensus_partition

    labels: list[str] = []
    label_to_idx: dict[str, int] = {}

    def _label_idx(name: str) -> int:
        if name not in label_to_idx:
            label_to_idx[name] = len(labels)
            labels.append(name)
        return label_to_idx[name]

    # Build (source, target, count) edges for each method → consensus.
    sources: list[int] = []
    targets: list[int] = []
    values: list[int] = []

    for method in methods:
        counts = df.groupby([f"{method}_cluster", consensus_col]).size()
        for (m_cluster, c_cluster), n in counts.items():
            s = _label_idx(f"{method}#{int(m_cluster)}")
            t = _label_idx(f"consensus#{int(c_cluster)}")
            sources.append(s)
            targets.append(t)
            values.append(int(n))

    fig = go.Figure(data=go.Sankey(
        node=dict(label=labels, pad=12, thickness=10),
        link=dict(source=sources, target=targets, value=values),
    ))
    fig.update_layout(
        title="Per-method clusters → consensus clusters",
        width=1100, height=700, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved method→consensus sankey to %s", save_path)
    return fig


# =============================================================================
# helpers
# =============================================================================


def _stratified_sample(partition: np.ndarray, target_n: int) -> np.ndarray:
    """Sample target_n indices keeping the partition's relative cluster sizes."""
    rng = np.random.default_rng(42)
    n = len(partition)
    if target_n >= n:
        return np.arange(n)
    chunks: list[np.ndarray] = []
    unique, counts = np.unique(partition, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        members = np.nonzero(partition == cluster_id)[0]
        keep_n = max(1, int(round(target_n * count / n)))
        keep_n = min(keep_n, len(members))
        chunks.append(rng.choice(members, size=keep_n, replace=False))
    return np.concatenate(chunks)
