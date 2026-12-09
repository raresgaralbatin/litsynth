"""Visualization functions for Phase 6 temporal analysis.

All functions return Plotly Figure objects (or matplotlib Figure for the
four-panel static comparison) and optionally save to disk. No computation
is performed here — inputs are the dataclasses from temporal.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:  # annotations only: the visualization layer never imports analysis code at run time
    from litsynth.text_mining.temporal import (
        ConnectivityTable,
        CrossTrackAgreement,
        DynamicBERTopicResult,
        LLMTemporalResult,
        TemporalSettings,
    )

log = logging.getLogger(__name__)


# =============================================================================
# Internal helpers
# =============================================================================


def _ensure_plotly():
    try:
        import plotly.express as px
        import plotly.graph_objects as go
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
    table: ConnectivityTable,
    title_suffix: str = "",
    save_path: Path | None = None,
    show_annotations: bool = True,
    sort_topics_by_prevalence: bool = True,
) -> Any:
    """Plotly heatmap: years (descending, y-axis) x topics (x-axis).

    Years descend so the most recent year sits at the top — matches Wilden A5.
    Topics are sorted by total prevalence (most prevalent on the left) so the
    eye lands on the dominant themes first. Cells are annotated with the
    integer connectivity % whenever the matrix is small enough to stay legible.
    """
    go, _ = _ensure_plotly()

    ct = table.table.copy()
    topics = list(table.topic_names)

    if sort_topics_by_prevalence:
        means = ct[topics].mean(axis=0).sort_values(ascending=False)
        topics = list(means.index)

    years_asc = sorted(ct.index.tolist())
    years_desc = list(reversed(years_asc))
    z = [[float(ct.loc[y, t]) if t in ct.columns else 0.0 for t in topics]
         for y in years_desc]

    lc_set = set(table.low_confidence_years)
    y_labels = [f"{y}*" if y in lc_set else str(y) for y in years_desc]

    annot = None
    if show_annotations and len(topics) * len(years_desc) <= 600:
        annot = [[f"{int(round(v))}" if v >= 1 else "" for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=topics,
            y=y_labels,
            colorscale="Blues",
            zmin=0,
            zmax=100,
            colorbar=dict(title="% papers", thickness=14),
            hoverongaps=False,
            hovertemplate="Year: %{y}<br>Topic: %{x}<br>%{z:.1f}%<extra></extra>",
            text=annot,
            texttemplate="%{text}" if annot else None,
            textfont=dict(size=9),
        )
    )

    title = f"Theme connectivity — {table.track}"
    if title_suffix:
        title += f" {title_suffix}"
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=15)),
        xaxis=dict(tickangle=-30, side="top", tickfont=dict(size=11)),
        yaxis=dict(tickfont=dict(size=10)),
        height=max(420, 22 * len(years_desc)),
        margin=dict(l=70, r=40, t=120, b=40),
        plot_bgcolor="white",
    )

    if save_path is not None:
        _save_fig(fig, save_path, also_png=True)

    return fig


# =============================================================================
# 2. Topic trend lines
# =============================================================================


def plot_topic_trends(
    table: ConnectivityTable,
    settings: TemporalSettings | None = None,
    topics: list[str] | None = None,
    save_path: Path | None = None,
    top_n: int = 8,
    emphasize_rolling: bool = True,
) -> Any:
    """Line chart: topic connectivity % over time.

    Defaults to the top-N topics by mean prevalence so the plot stays readable
    on a corpus with 10+ topics. The rolling average is drawn as a solid line
    and the raw year-by-year series fades to a dotted secondary line so the
    overall trend dominates and noisy single-year spikes do not.
    """
    go, px = _ensure_plotly()

    ct = table.table.copy()
    show_topics = topics if topics else table.topic_names
    show_topics = [t for t in show_topics if t in ct.columns]

    if not topics and len(show_topics) > top_n:
        means = ct[show_topics].mean(axis=0).sort_values(ascending=False)
        show_topics = list(means.index[:top_n])

    rolling_window = getattr(settings, "rolling_window", 5) if settings else 5
    show_rolling = getattr(settings, "show_rolling_average", True) if settings else True
    lc_set = set(table.low_confidence_years)

    fig = go.Figure()

    palette = (
        px.colors.qualitative.D3 + px.colors.qualitative.Set2
    )  # 10 + 8 distinct hues
    for i, topic in enumerate(show_topics):
        color = palette[i % len(palette)]
        series = ct[topic].sort_index()

        if show_rolling and emphasize_rolling:
            # Faded raw line, bold rolling line
            rolling = series.rolling(rolling_window, min_periods=1, center=True).mean()
            fig.add_trace(go.Scatter(
                x=series.index.tolist(),
                y=series.values.tolist(),
                name=topic,
                legendgroup=topic,
                line=dict(color=color, width=1, dash="dot"),
                mode="lines",
                opacity=0.35,
                showlegend=False,
                hovertemplate=f"<b>{topic}</b> (raw)<br>Year: %{{x}}<br>%{{y:.1f}}%<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=rolling.index.tolist(),
                y=rolling.values.tolist(),
                name=topic,
                legendgroup=topic,
                line=dict(color=color, width=2.6),
                mode="lines",
                hovertemplate=(
                    f"<b>{topic}</b> ({rolling_window}-yr avg)"
                    "<br>Year: %{x}<br>%{y:.1f}%<extra></extra>"
                ),
            ))
        else:
            fig.add_trace(go.Scatter(
                x=series.index.tolist(),
                y=series.values.tolist(),
                name=topic,
                line=dict(color=color, width=2),
                mode="lines+markers",
                marker=dict(size=4),
                hovertemplate=f"<b>{topic}</b><br>Year: %{{x}}<br>%{{y:.1f}}%<extra></extra>",
            ))

    # Subtle gray bands for low-confidence years
    for yr in lc_set:
        fig.add_vrect(
            x0=yr - 0.5, x1=yr + 0.5,
            fillcolor="LightGray", opacity=0.18, line_width=0,
        )

    suffix = f"top {len(show_topics)}" if topics is None and len(show_topics) < len(table.topic_names) else f"{len(show_topics)} topics"
    fig.update_layout(
        title=f"Topic prevalence over time — {table.track} ({suffix})",
        xaxis_title="Year",
        yaxis_title="% of papers in topic",
        yaxis=dict(range=[0, None], gridcolor="#eaeaea"),
        xaxis=dict(gridcolor="#eaeaea", dtick=5),
        hovermode="x unified",
        legend=dict(
            orientation="v",
            x=1.02, y=1.0,
            xanchor="left",
            font=dict(size=10),
        ),
        height=520,
        margin=dict(l=60, r=200, t=60, b=50),
        plot_bgcolor="white",
    )

    if save_path is not None:
        _save_fig(fig, save_path)

    return fig


# =============================================================================
# 3. Dynamic BERTopic
# =============================================================================


def plot_dynamic_bertopic(
    result: DynamicBERTopicResult,
    save_path: Path | None = None,
) -> Any:
    """Wrap BERTopic's built-in over-time visualization.

    Replaces topic ID integers in the legend with LLM labels.
    """
    go, px = _ensure_plotly()
    try:
        import bertopic  # noqa: F401  (availability check only)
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
    # Colors MUST match the static BERTopic outputs (barchart / scatter /
    # wordclouds), which map topic_id → PALETTE via the shared helper.
    from litsynth.visualization.topic_plots import topic_color_map_from_ids
    color_map = topic_color_map_from_ids(
        {int(t) for t in topic_ids} | {int(t) for t in result.topic_labels}
    )

    fig = go.Figure()
    for tid in topic_ids:
        if tid == -1:
            continue
        subset = tot[tot["Topic"] == tid]
        label = result.topic_labels.get(int(tid), f"Topic {tid}")
        color = color_map[int(tid)]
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
    result: LLMTemporalResult,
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
    agreement: CrossTrackAgreement,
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
    agreement: CrossTrackAgreement,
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
    tables: dict[str, ConnectivityTable],
    save_path: Path | None = None,
) -> Any:
    """2×2 matplotlib grid of connectivity heatmaps, one per track.

    Same year range and same color scale across all panels for direct
    cross-track comparison.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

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


# =============================================================================
# 9. Sankey theme transitions across decades / year-bins
# =============================================================================


def plot_theme_sankey(
    doc_topics: pd.DataFrame,
    topic_labels: dict[int, str] | None = None,
    year_bins: list[tuple[int, int]] | None = None,
    min_papers: int = 5,
) -> Any:
    """Sankey diagram showing how a topic's share of the corpus evolves
    across coarse year-bins (default decades). Useful as the "theme-river"
    alternative to a streamgraph when the supervisor wants discrete period
    comparisons rather than continuous trajectories.

    Reads only ``doc_topics`` (uid, topic_id, year) so it works on any
    BERTopic output folder regardless of the embedding/hyperparameter config
    that produced it. Outlier topic (-1) is excluded.

    Args:
        doc_topics: DataFrame with at least ``topic_id`` and ``year`` columns.
        topic_labels: optional ``{topic_id: human-readable label}`` for node text.
        year_bins: list of ``(low, high)`` inclusive ranges. Defaults to
                   non-overlapping decades inferred from the data.
        min_papers: skip topics with < min_papers in ANY bin (drops noisy
                    flows that would clutter the figure).
    """
    go, _px = _ensure_plotly()

    df = doc_topics[doc_topics["topic_id"] != -1].copy()
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    if year_bins is None:
        y_min = int(df["year"].min()) // 10 * 10
        y_max = int(df["year"].max()) // 10 * 10 + 9
        year_bins = [(y, y + 9) for y in range(y_min, y_max + 1, 10)]

    def _bin_label(lo: int, hi: int) -> str:
        return f"{lo}–{hi}" if lo != hi else f"{lo}"

    bin_labels = [_bin_label(lo, hi) for lo, hi in year_bins]

    # Per-bin per-topic counts
    rows = []
    for lo, hi in year_bins:
        bin_df = df[(df["year"] >= lo) & (df["year"] <= hi)]
        for tid, n in bin_df["topic_id"].value_counts().items():
            if n >= min_papers:
                rows.append({"bin": _bin_label(lo, hi), "topic_id": int(tid), "n": int(n)})
    if not rows:
        return go.Figure()
    flow = pd.DataFrame(rows)

    # Sankey nodes: one per (bin, topic_id). Layer index = bin index.
    nodes_per_bin = {b: sorted(flow[flow["bin"] == b]["topic_id"].unique())
                     for b in bin_labels}
    node_id: dict[tuple[str, int], int] = {}
    node_labels: list[str] = []
    node_colors: list[str] = []
    palette = [
        "#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3",
        "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd",
        "#ccebc5", "#ffed6f", "#a6cee3", "#1f78b4", "#b2df8a",
    ]
    for b in bin_labels:
        for t in nodes_per_bin[b]:
            node_id[(b, t)] = len(node_labels)
            lab = topic_labels.get(t) if topic_labels else None
            node_labels.append(f"{b} • T{t}" + (f": {lab[:30]}" if lab else ""))
            node_colors.append(palette[t % len(palette)])

    # Links: T_t in bin_i → T_t in bin_{i+1} (only when the topic exists in both)
    src, tgt, val = [], [], []
    for i, b in enumerate(bin_labels[:-1]):
        b_next = bin_labels[i + 1]
        for t in nodes_per_bin[b]:
            if t in nodes_per_bin[b_next]:
                src.append(node_id[(b, t)])
                tgt.append(node_id[(b_next, t)])
                # link width = min of the two endpoints' counts so a topic
                # that grew/shrunk shows the smaller side as the bottleneck
                cnt_a = int(flow[(flow.bin == b) & (flow.topic_id == t)]["n"].iloc[0])
                cnt_b = int(flow[(flow.bin == b_next) & (flow.topic_id == t)]["n"].iloc[0])
                val.append(min(cnt_a, cnt_b))

    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=node_labels, color=node_colors, pad=12, thickness=14,
                  line=dict(color="#333", width=0.4)),
        link=dict(source=src, target=tgt, value=val,
                  color="rgba(140,140,140,0.30)"),
    ))
    fig.update_layout(
        title=dict(text="Theme persistence across year-bins (Sankey)",
                   x=0.5, xanchor="center"),
        height=max(450, 24 * sum(len(v) for v in nodes_per_bin.values()) + 100),
        width=max(900, 220 * len(bin_labels)),
        template="plotly_white",
        font=dict(size=11),
    )
    return fig


# =============================================================================
# 10. Streamgraph (smoothed stacked area) of topic prevalence over time
# =============================================================================


def plot_streamgraph(
    doc_topics: pd.DataFrame,
    topic_labels: dict[int, str] | None = None,
    smooth_window: int = 3,
) -> Any:
    """Streamgraph (ThemeRiver, Havre 2002) of topic prevalence by year.
    Stacked-area chart centred on zero with a rolling-mean smoothing, so the
    eye reads relative theme growth/decline rather than absolute counts.

    Computed from ``doc_topics`` (year + topic_id) only — config-independent.
    Outlier topic (-1) excluded.

    Args:
        doc_topics: DataFrame with ``year`` and ``topic_id`` columns.
        topic_labels: optional ``{topic_id: label}`` for legend text.
        smooth_window: rolling mean window in years (default 3). Set to 1
                       to disable smoothing.
    """
    go, _px = _ensure_plotly()

    df = doc_topics[doc_topics["topic_id"] != -1].copy()
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    # Year × topic count matrix
    mat = (df.groupby(["year", "topic_id"]).size()
             .unstack(fill_value=0)
             .sort_index())
    # Ensure contiguous years (fill missing with zero so the area doesn't gap)
    full_idx = pd.RangeIndex(int(mat.index.min()), int(mat.index.max()) + 1)
    mat = mat.reindex(full_idx, fill_value=0)
    if smooth_window > 1:
        mat = mat.rolling(window=smooth_window, min_periods=1, center=True).mean()

    palette = [
        "#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3",
        "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd",
        "#ccebc5", "#ffed6f", "#a6cee3", "#1f78b4", "#b2df8a",
        "#33a02c", "#fb9a99", "#e31a1c", "#fdbf6f", "#ff7f00",
        "#cab2d6", "#6a3d9a", "#b15928",
    ]

    # Centring: at each year, total height = sum of topic counts; baseline =
    # -total/2 so the streamgraph is symmetric about y=0.
    total = mat.sum(axis=1).values
    baseline = -total / 2.0

    fig = go.Figure()
    # Stack each topic's slab between running_lower and running_lower + counts
    running = baseline.copy()
    topic_ids = list(mat.columns)
    for i, tid in enumerate(topic_ids):
        col = mat[tid].values
        upper = running + col
        label = (topic_labels.get(int(tid)) if topic_labels else None) or f"Topic {tid}"
        fig.add_trace(go.Scatter(
            x=list(mat.index) + list(mat.index)[::-1],
            y=list(upper) + list(running)[::-1],
            fill="toself", mode="none",
            fillcolor=palette[i % len(palette)],
            name=label,
            hovertemplate=f"{label}<br>year=%{{x}}<br>count≈%{{customdata:.1f}}<extra></extra>",
            customdata=col,
            opacity=0.85,
        ))
        running = upper

    fig.update_layout(
        title=dict(text=f"Topic prevalence streamgraph "
                        f"({smooth_window}-year rolling mean, centred)",
                   x=0.5, xanchor="center"),
        xaxis=dict(title="Year", showgrid=False),
        yaxis=dict(title="Papers (centred)", zeroline=True,
                   zerolinecolor="#888", showgrid=False),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="v", x=1.02, y=1.0, font=dict(size=10)),
        height=520, width=1200,
        margin=dict(l=60, r=300, t=70, b=50),
    )
    return fig

