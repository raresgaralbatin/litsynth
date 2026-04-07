"""Visualization functions for Phase 6 temporal analysis.

All functions return Plotly Figure objects (or matplotlib Figure for the
four-panel static comparison) and optionally save to disk. No computation
is performed here — inputs are the dataclasses from temporal.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# =============================================================================
# Internal helpers
# =============================================================================


def _ensure_plotly():
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        return go, px
    except ImportError as e:
        raise RuntimeError("plotly is required for temporal plots. pip install plotly") from e


def _save_fig(fig, path: Path, also_png: bool = False) -> None:
    """Save a plotly figure to HTML and optionally PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path))
    log.info("Saved: %s", path)
    if also_png:
        png_path = path.with_suffix(".png")
        try:
            fig.write_image(str(png_path))
            log.info("Saved: %s", png_path)
        except Exception as e:
            log.warning("Could not write PNG (kaleido not installed?): %s", e)


# =============================================================================
# 1. Connectivity heatmap
# =============================================================================


def plot_connectivity_heatmap(
    table: "ConnectivityTable",
    title_suffix: str = "",
    save_path: Path | None = None,
) -> Any:
    """Plotly heatmap: years (descending, y-axis) × topics (x-axis).

    Color scale: Blues sequential, same scale for all tracks so cross-track
    comparison is direct. Low-confidence years: dashed horizontal annotation.
    Cells at 0 connectivity: shown as white (not dark blue) via colorscale trick.
    """
    go, px = _ensure_plotly()

    ct = table.table.copy()
    years_asc = sorted(ct.index.tolist())
    topics = table.topic_names

    # Build matrix (years descending on y-axis = reversed)
    years_desc = list(reversed(years_asc))
    z = [[float(ct.loc[y, t]) if t in ct.columns else 0.0 for t in topics] for y in years_desc]

    # Year tick labels with asterisk for low-confidence
    lc_set = set(table.low_confidence_years)
    y_labels = [f"{y}*" if y in lc_set else str(y) for y in years_desc]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=topics,
            y=y_labels,
            colorscale="Blues",
            zmin=0,
            zmax=100,
            colorbar=dict(title="% papers"),
            hoverongaps=False,
            hovertemplate="Year: %{y}<br>Topic: %{x}<br>%{z:.1f}%<extra></extra>",
        )
    )

    # Dashed lines for low-confidence years
    for i, yr in enumerate(years_desc):
        if yr in lc_set:
            fig.add_shape(
                type="line",
                x0=-0.5, x1=len(topics) - 0.5,
                y0=i - 0.5, y1=i - 0.5,
                line=dict(color="orange", width=1, dash="dot"),
            )

    title = f"Theme connectivity — {table.track}"
    if title_suffix:
        title += f" {title_suffix}"
    fig.update_layout(
        title=title,
        xaxis_tickangle=-45,
        height=max(400, 20 * len(years_desc)),
        margin=dict(l=80, r=40, t=60, b=120),
    )

    if save_path is not None:
        _save_fig(fig, save_path, also_png=True)

    return fig


# =============================================================================
# 2. Topic trend lines
# =============================================================================


def plot_topic_trends(
    table: "ConnectivityTable",
    settings: "TemporalSettings | None" = None,
    topics: list[str] | None = None,
    save_path: Path | None = None,
) -> Any:
    """Line chart: topic connectivity % over time, with optional rolling average.

    Args:
        table: ConnectivityTable from TemporalAnalyzer.
        settings: TemporalSettings for rolling window config.
        topics: specific topics to show; if None show all in table.topic_names.
        save_path: if provided, write HTML here.
    """
    go, px = _ensure_plotly()

    ct = table.table.copy()
    show_topics = topics if topics else table.topic_names
    show_topics = [t for t in show_topics if t in ct.columns]

    rolling_window = getattr(settings, "rolling_window", 5) if settings else 5
    show_rolling = getattr(settings, "show_rolling_average", True) if settings else True
    lc_set = set(table.low_confidence_years)

    fig = go.Figure()

    colors = px.colors.qualitative.Plotly
    for i, topic in enumerate(show_topics):
        color = colors[i % len(colors)]
        series = ct[topic].sort_index()
        fig.add_trace(go.Scatter(
            x=series.index.tolist(),
            y=series.values.tolist(),
            name=topic,
            line=dict(color=color, width=2),
            mode="lines+markers",
            hovertemplate=f"<b>{topic}</b><br>Year: %{{x}}<br>%{{y:.1f}}%<extra></extra>",
        ))
        if show_rolling:
            rolling = series.rolling(rolling_window, min_periods=1, center=True).mean()
            fig.add_trace(go.Scatter(
                x=rolling.index.tolist(),
                y=rolling.values.tolist(),
                name=f"{topic} ({rolling_window}yr avg)",
                line=dict(color=color, width=1.5, dash="dash"),
                mode="lines",
                showlegend=False,
                hovertemplate=f"<b>{topic} ({rolling_window}yr avg)</b><br>Year: %{{x}}<br>%{{y:.1f}}%<extra></extra>",
            ))

    # Shade low-confidence years
    all_years = sorted(ct.index.tolist())
    for yr in all_years:
        if yr in lc_set:
            fig.add_vrect(
                x0=yr - 0.5, x1=yr + 0.5,
                fillcolor="LightGray", opacity=0.3, line_width=0,
            )

    fig.update_layout(
        title=f"Topic prevalence over time — {table.track}",
        xaxis_title="Year",
        yaxis_title="% of papers in topic",
        yaxis=dict(range=[0, None]),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
        height=500,
    )

    if save_path is not None:
        _save_fig(fig, save_path)

    return fig


# =============================================================================
# 3. Dynamic BERTopic
# =============================================================================


def plot_dynamic_bertopic(
    result: "DynamicBERTopicResult",
    save_path: Path | None = None,
) -> Any:
    """Wrap BERTopic's built-in over-time visualization.

    Replaces topic ID integers in the legend with LLM labels.
    """
    go, px = _ensure_plotly()
    try:
        from bertopic import BERTopic
    except ImportError as e:
        raise RuntimeError("bertopic not installed") from e

    tot = result.topics_over_time_df
    if tot is None or len(tot) == 0:
        fig = go.Figure()
        fig.update_layout(title="Dynamic BERTopic — no data")
        return fig

    # Build plotly figure from the topics_over_time DataFrame
    # (same as BERTopic's visualize_topics_over_time but we control labels)
    topic_ids = sorted(tot["Topic"].unique())
    colors = px.colors.qualitative.Plotly

    fig = go.Figure()
    for i, tid in enumerate(topic_ids):
        if tid == -1:
            continue
        subset = tot[tot["Topic"] == tid]
        label = result.topic_labels.get(int(tid), f"Topic {tid}")
        color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=subset["Timestamp"].tolist(),
            y=subset["Frequency"].tolist(),
            name=label[:40],  # truncate long labels
            line=dict(color=color, width=2),
            mode="lines+markers",
            hovertemplate=f"<b>{label[:60]}</b><br>Year: %{{x}}<br>Freq: %{{y:.1f}}<extra></extra>",
        ))

    fig.update_layout(
        title="Dynamic BERTopic — topic evolution over time",
        xaxis_title="Year",
        yaxis_title="Frequency",
        legend=dict(orientation="h", y=-0.3, font=dict(size=9)),
        height=550,
        hovermode="x unified",
    )

    if save_path is not None:
        _save_fig(fig, save_path)

    return fig


# =============================================================================
# 4. LLM temporal stacked area
# =============================================================================


def plot_llm_temporal_stacked(
    result: "LLMTemporalResult",
    field: str,
    save_path: Path | None = None,
) -> Any:
    """Stacked area chart for a LLM-extracted temporal distribution.

    Args:
        result: LLMTemporalResult from TemporalAnalyzer.
        field: one of 'methodology_by_year', 'level_of_analysis_by_year',
               'flow_engagement_by_year', 'flow_dimensions_by_year'.
    """
    go, px = _ensure_plotly()

    df_map = {
        "methodology_by_year": result.methodology_by_year,
        "level_of_analysis_by_year": result.level_of_analysis_by_year,
        "flow_engagement_by_year": result.flow_engagement_by_year,
        "flow_dimensions_by_year": result.flow_dimensions_by_year,
    }
    if field not in df_map:
        raise ValueError(f"Unknown field: {field}. Choose from: {list(df_map.keys())}")

    df = df_map[field]
    fig = go.Figure()

    if len(df) == 0 or result.is_mock:
        fig.update_layout(
            title=f"{field} distribution over time (NO DATA — MOCK)",
            annotations=[dict(
                text="MOCK DATA — run Phase 5 with real API key for actual results",
                x=0.5, y=0.5, xref="paper", yref="paper",
                showarrow=False, font=dict(size=16, color="red"),
            )],
        )
        if save_path is not None:
            _save_fig(fig, save_path)
        return fig

    colors = px.colors.qualitative.Plotly
    years = df.index.tolist()
    for i, col in enumerate(df.columns):
        fig.add_trace(go.Scatter(
            x=years, y=df[col].tolist(),
            name=col,
            mode="lines",
            stackgroup="one",
            line=dict(color=colors[i % len(colors)], width=0.5),
            hovertemplate=f"<b>{col}</b><br>Year: %{{x}}<br>%{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(
        title=f"{field.replace('_by_year', '').replace('_', ' ').title()} distribution over time",
        xaxis_title="Year",
        yaxis_title="% of papers",
        legend=dict(orientation="h", y=-0.25, font=dict(size=9)),
        height=480,
    )

    if save_path is not None:
        _save_fig(fig, save_path)

    return fig


# =============================================================================
# 5. Cross-track correlation
# =============================================================================


def plot_cross_track_correlation(
    agreement: "CrossTrackAgreement",
    save_path: Path | None = None,
) -> Any:
    """Line chart of Pearson r between track pairs over years."""
    go, px = _ensure_plotly()

    fig = go.Figure()
    colors = {"bertopic_vs_lda": "#1f77b4", "bertopic_vs_nmf": "#ff7f0e",
               "bertopic_vs_cooccurrence": "#2ca02c", "lda_vs_nmf": "#d62728"}

    for key, df in agreement.pairwise_correlations.items():
        if df.empty:
            continue
        color = colors.get(key, None)
        fig.add_trace(go.Scatter(
            x=df["year"].tolist(), y=df["correlation"].tolist(),
            name=key.replace("_vs_", " × ").replace("_", " "),
            line=dict(color=color, width=2),
            mode="lines+markers",
            hovertemplate=f"<b>{key}</b><br>Year: %{{x}}<br>r = %{{y:.3f}}<extra></extra>",
        ))

    # Reference line at r=0.7
    fig.add_hline(y=0.7, line_dash="dot", line_color="gray",
                  annotation_text="strong agreement (r=0.7)", annotation_position="bottom right")

    fig.update_layout(
        title="Cross-track agreement over time (Pearson r)",
        xaxis_title="Year",
        yaxis_title="Pearson r",
        yaxis=dict(range=[-1, 1]),
        hovermode="x unified",
        height=450,
    )

    if save_path is not None:
        _save_fig(fig, save_path)

    return fig


# =============================================================================
# 6. Gini over time
# =============================================================================


def plot_gini_over_time(
    agreement: "CrossTrackAgreement",
    save_path: Path | None = None,
) -> Any:
    """Line chart of Gini concentration coefficient per track per year."""
    go, px = _ensure_plotly()

    gini_df = agreement.gini_by_year
    fig = go.Figure()
    colors = {"cooccurrence_gini": "#1f77b4", "bertopic_gini": "#ff7f0e",
               "lda_gini": "#2ca02c", "nmf_gini": "#d62728"}

    gini_cols = [c for c in gini_df.columns if c.endswith("_gini")]
    for col in gini_cols:
        label = col.replace("_gini", "")
        fig.add_trace(go.Scatter(
            x=gini_df["year"].tolist(),
            y=gini_df[col].tolist(),
            name=label,
            line=dict(color=colors.get(col), width=2),
            mode="lines+markers",
            hovertemplate=f"<b>{label}</b><br>Year: %{{x}}<br>Gini = %{{y:.3f}}<extra></extra>",
        ))

    fig.update_layout(
        title="Topic concentration over time (Gini coefficient)",
        xaxis_title="Year",
        yaxis_title="Gini coefficient",
        yaxis=dict(range=[0, 1]),
        hovermode="x unified",
        height=420,
    )

    if save_path is not None:
        _save_fig(fig, save_path)

    return fig


# =============================================================================
# 7. Four-panel static comparison (matplotlib)
# =============================================================================


def plot_four_panel_comparison(
    tables: dict[str, "ConnectivityTable"],
    save_path: Path | None = None,
) -> Any:
    """2×2 matplotlib grid of connectivity heatmaps, one per track.

    Same year range and same color scale across all panels for direct
    cross-track comparison.
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.patches import Patch

    track_order = ["cooccurrence", "bertopic", "lda", "nmf"]
    track_titles = {
        "cooccurrence": "Co-occurrence (Track A)",
        "bertopic": "BERTopic (Track B)",
        "lda": "LDA (Track C)",
        "nmf": "NMF (Track C)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    axes_flat = axes.flatten()

    # Determine global year range across all tables
    all_years_set: set[int] = set()
    for ct in tables.values():
        all_years_set.update(ct.table.index.tolist())
    all_years = sorted(all_years_set)

    norm = mcolors.Normalize(vmin=0, vmax=100)
    cmap = plt.cm.Blues

    for ax, track in zip(axes_flat, track_order):
        if track not in tables:
            ax.set_visible(False)
            continue
        ct = tables[track]
        topics = ct.topic_names[:10]
        # Align to global years
        tbl = ct.table.reindex(all_years, fill_value=0.0)
        z = tbl[topics].values  # (n_years, n_topics)

        years_desc = list(reversed(all_years))
        z_plot = z[::-1]  # descending

        im = ax.imshow(z_plot, aspect="auto", cmap=cmap, norm=norm,
                       interpolation="nearest")

        ax.set_xticks(range(len(topics)))
        ax.set_xticklabels([t[:18] for t in topics], rotation=45, ha="right", fontsize=8)
        # Show every 5th year on y-axis
        ytick_pos = [i for i, y in enumerate(years_desc) if y % 5 == 0]
        ytick_labels = [str(years_desc[i]) for i in ytick_pos]
        ax.set_yticks(ytick_pos)
        ax.set_yticklabels(ytick_labels, fontsize=8)

        # Mark low-confidence years with orange dotted line
        lc_set = set(ct.low_confidence_years)
        for i, y in enumerate(years_desc):
            if y in lc_set:
                ax.axhline(y=i - 0.5, color="orange", linewidth=0.8, linestyle="--", alpha=0.6)

        ax.set_title(track_titles.get(track, track), fontsize=12, fontweight="bold", pad=8)

    plt.colorbar(im, ax=axes_flat, orientation="vertical", shrink=0.6, pad=0.02,
                 label="% of papers in topic")
    plt.suptitle(
        "Theme connectivity across all four tracks (same color scale: 0–100%)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=200, bbox_inches="tight")
        log.info("Saved four-panel figure: %s", save_path)

    return fig
