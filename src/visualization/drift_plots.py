"""Visualizations for the semantic-drift analysis.

Four figures, all Plotly:
  - plot_centroid_drift_trajectory: line chart of cosine-to-first-bin over time
                                    (Approach A — "how far has 'flow' drifted?")
  - plot_centroid_cosine_heatmap:   pairwise cosine heatmap between bin centroids
  - plot_neighbor_streamgraph:      per-bin neighbor evolution as a streamgraph
                                    (Approach B — "which words orbited 'flow' when?")
  - plot_neighborhood_jaccard_heatmap: pairwise Jaccard between bin neighbor sets
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


def plot_centroid_drift_trajectory(
    drift_from_first: pd.Series,
    seed_concept: str,
    save_path: Path | None = None,
) -> go.Figure:
    """Line chart of cosine-to-first-bin over time.

    Y-axis is cosine similarity, so 1.0 = same as first bin, lower = more drifted.
    For readability, also show drift = 1 - cosine on a secondary y-axis.
    """
    bins = list(drift_from_first.index)
    cosines = drift_from_first.to_numpy()
    drifts = 1.0 - cosines

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bins, y=cosines, mode="lines+markers", name="cosine to first bin",
        line=dict(color="#1f77b4", width=2),
        marker=dict(size=10),
        hovertemplate="%{x}: cosine = %{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=bins, y=drifts, mode="lines+markers", name="drift (1 − cosine)",
        line=dict(color="#d62728", width=2, dash="dash"),
        marker=dict(size=8),
        yaxis="y2",
        hovertemplate="%{x}: drift = %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Semantic drift of '{seed_concept}' — SPECTER centroid cosine to first bin",
        xaxis=dict(title="time bin"),
        yaxis=dict(title="cosine similarity to first-bin centroid", side="left",
                   range=[max(0, cosines.min() - 0.05), 1.02]),
        yaxis2=dict(title="drift (1 − cosine)", side="right", overlaying="y",
                    range=[-0.02, max(0.05, drifts.max() + 0.05)]),
        legend=dict(x=0.02, y=0.98),
        width=900, height=500, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved centroid drift trajectory to %s", save_path)
    return fig


def plot_centroid_cosine_heatmap(
    cosine_matrix: pd.DataFrame,
    seed_concept: str,
    save_path: Path | None = None,
) -> go.Figure:
    """B × B heatmap of pairwise centroid cosine between bins."""
    fig = go.Figure(data=go.Heatmap(
        z=cosine_matrix.to_numpy(),
        x=list(cosine_matrix.columns),
        y=list(cosine_matrix.index),
        colorscale="Viridis",
        zmin=float(cosine_matrix.to_numpy().min()), zmax=1.0,
        text=cosine_matrix.round(3).to_numpy(),
        texttemplate="%{text}",
        colorbar=dict(title="cosine"),
    ))
    fig.update_layout(
        title=f"Pairwise centroid cosine between bins — '{seed_concept}'",
        xaxis_title="bin", yaxis_title="bin",
        width=650, height=600, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved centroid cosine heatmap to %s", save_path)
    return fig


def plot_neighbor_streamgraph(
    neighbor_evolution_df: pd.DataFrame,
    seed_concept: str,
    save_path: Path | None = None,
) -> go.Figure:
    """Streamgraph of per-bin neighbor similarities.

    X-axis is time bins; Y-axis (stacked) is similarity-weighted band height per
    neighbor word. Each word that appears as a neighbor in any bin gets its own
    band; bands swell/shrink with cosine similarity per bin and drop to 0 in
    bins where the word is not a neighbor.
    """
    if neighbor_evolution_df.empty:
        fig = go.Figure()
        fig.update_layout(title="(no neighbor data)", template="plotly_white")
        return fig

    bins = sorted(neighbor_evolution_df["bin"].unique(), key=_bin_sort_key)
    all_neighbors = sorted(neighbor_evolution_df["neighbor"].unique())

    # Pivot to (bins × neighbors) similarity matrix; fill missing as 0.
    pivot = neighbor_evolution_df.pivot_table(
        index="bin", columns="neighbor", values="similarity", fill_value=0.0,
    ).reindex(bins)

    fig = go.Figure()
    for word in all_neighbors:
        values = pivot[word].to_numpy() if word in pivot.columns else np.zeros(len(bins))
        fig.add_trace(go.Scatter(
            x=bins, y=values, mode="lines",
            name=word, stackgroup="streamgraph",
            line=dict(width=0.5),
            hovertemplate=f"{word}: %{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        title=f"Neighbor evolution of '{seed_concept}' (streamgraph)",
        xaxis_title="time bin",
        yaxis_title="similarity (stacked)",
        legend=dict(title="neighbor"),
        width=1100, height=600, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved neighbor streamgraph to %s", save_path)
    return fig


def plot_neighborhood_jaccard_heatmap(
    jaccard_matrix: pd.DataFrame,
    seed_concept: str,
    save_path: Path | None = None,
) -> go.Figure:
    """B × B heatmap of Jaccard overlap between bin neighbor sets."""
    fig = go.Figure(data=go.Heatmap(
        z=jaccard_matrix.to_numpy(),
        x=list(jaccard_matrix.columns),
        y=list(jaccard_matrix.index),
        colorscale="Cividis",
        zmin=0.0, zmax=1.0,
        text=jaccard_matrix.round(3).to_numpy(),
        texttemplate="%{text}",
        colorbar=dict(title="Jaccard"),
    ))
    fig.update_layout(
        title=f"Pairwise neighborhood Jaccard between bins — '{seed_concept}'",
        xaxis_title="bin", yaxis_title="bin",
        width=650, height=600, template="plotly_white",
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Saved neighborhood Jaccard heatmap to %s", save_path)
    return fig


# =============================================================================
# Helpers
# =============================================================================


def _bin_sort_key(bin_label: str) -> int:
    """Sort bins chronologically by leading integer year."""
    # Bin labels look like "1990s", "1990-1994", "1980-1989"
    digits = ""
    for ch in bin_label:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    return int(digits) if digits else 0
