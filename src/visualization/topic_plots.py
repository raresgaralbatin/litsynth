"""Visualization functions for BERTopic (Track B) and classical LSA/LDA/NMF (Track C).

All functions return Plotly figures or matplotlib figures. None of them modify
their input result objects — they only read from them. Interactive figures are
saved as HTML; static figures as PNG at 200 DPI.

The qualitative color palette is shared across all tracks for visual consistency.

Track B functions (BERTopic):
  plot_topic_scatter, plot_topic_barchart, plot_topic_heatmap,
  plot_topic_wordcloud_grid, plot_intertopic_distance, save_topic_plots

Track C functions (LSA + LDA + NMF):
  plot_coherence_grid, plot_comparison_table, plot_multi_metric_radar,
  plot_jaccard_heatmap, plot_irbo_heatmap, plot_classical_wordcloud_grid,
  save_classical_plots
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

if TYPE_CHECKING:
    from src.ingestion.base import ProcessedCorpus
    from src.text_mining.bertopic_model import BERTopicResult
    from src.text_mining.classical import ClassicalResult, ComparisonResult

logger = logging.getLogger(__name__)

# Shared qualitative palette — same as Phase 2 for cross-track consistency.
PALETTE = [
    "#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3",
    "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd",
    "#ccebc5", "#ffed6f", "#a6cee3", "#1f78b4", "#b2df8a",
    "#33a02c", "#fb9a99", "#e31a1c", "#fdbf6f", "#ff7f00",
]

OUTLIER_COLOR = "#888888"


def _get_label(result: "BERTopicResult", topic_id: int) -> str:
    """Get the best available label for a topic (LLM > auto)."""
    kw = result.topic_keywords.get(topic_id, {})
    llm = kw.get("label_llm", "")
    if llm:
        return llm
    auto = kw.get("label_auto", "")
    if auto:
        return auto
    return f"Topic {topic_id}"


def topic_color_map_from_ids(topic_ids: "list[int] | set[int]") -> dict[int, str]:
    """Build topic_id → hex color mapping from a set of topic ids.

    Public shared helper: every BERTopic visualization (static barchart /
    scatter / wordclouds AND the temporal dynamic-BERTopic plot) must go
    through this so the same topic always gets the same color across views.
    """
    cmap = {-1: OUTLIER_COLOR}
    for i, tid in enumerate(sorted(t for t in topic_ids if t != -1)):
        cmap[tid] = PALETTE[i % len(PALETTE)]
    return cmap


def _topic_color_map(result: "BERTopicResult") -> dict[int, str]:
    """Build topic_id → hex color mapping."""
    return topic_color_map_from_ids(result.topic_keywords.keys())


# ---------------------------------------------------------------------------
# 1. Topic scatter plot (interactive Plotly)
# ---------------------------------------------------------------------------


def plot_topic_scatter(result: "BERTopicResult") -> go.Figure:
    """Interactive scatter plot of all papers in 2D UMAP embedding space.

    Point color: topic assignment. Size: 6px (4px for outliers).
    Hover: paper title, year, topic label, probability.
    """
    df = result.doc_topics.copy()
    df["x"] = result.embeddings_2d[:, 0]
    df["y"] = result.embeddings_2d[:, 1]
    df["label"] = df["topic_id"].map(lambda tid: _get_label(result, tid))
    df["title_short"] = df["uid"].str[:60]  # truncate

    color_map = _topic_color_map(result)
    n_topics = len([t for t in result.topic_keywords if t != -1])

    # Sort so outliers are drawn first (behind topic points)
    df = df.sort_values("is_outlier", ascending=False)

    fig = go.Figure()

    # Plot each topic as a separate trace for legend control
    topic_ids = sorted(df["topic_id"].unique())
    for tid in topic_ids:
        sub = df[df["topic_id"] == tid]
        is_outlier = tid == -1
        label = "Outliers" if is_outlier else _get_label(result, tid)
        fig.add_trace(go.Scatter(
            x=sub["x"],
            y=sub["y"],
            mode="markers",
            name=label,
            marker=dict(
                size=4 if is_outlier else 6,
                color=color_map.get(tid, OUTLIER_COLOR),
                opacity=0.4 if is_outlier else 0.8,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Year: %{customdata[1]}<br>"
                "Topic: %{customdata[2]}<br>"
                "Prob: %{customdata[3]:.3f}<extra></extra>"
            ),
            customdata=sub[["uid", "year", "label", "topic_probability"]].values,
        ))

    fig.update_layout(
        title=f"BERTopic — {len(df)} papers, {n_topics} topics",
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        template="plotly_white",
        legend_title="Topic",
        width=1000,
        height=700,
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Topic bar chart (interactive Plotly)
# ---------------------------------------------------------------------------


def plot_topic_barchart(result: "BERTopicResult") -> go.Figure:
    """Supervisor-style topic-size bar chart: one vertical bar per topic
    sorted by paper count descending, with a side legend showing the
    semantic topic label for each bar. Each topic gets its own trace so
    the legend can carry "Topic N: <label>" entries — same pattern used
    in ``archive/bertopic_k23/bar_topics.html``.

    Hover:
      Topic N
      <label>
      Papers: N
      Top keywords: kw1, kw2, kw3, ...
    """
    color_map = _topic_color_map(result)

    items = [
        (tid, info) for tid, info in result.topic_keywords.items() if tid != -1
    ]
    items.sort(key=lambda t: t[1].get("size", 0), reverse=True)
    if not items:
        return go.Figure()

    # Count outliers (topic -1) for the subtle footnote — drawn from
    # doc_topics so it's accurate even when topic_keywords doesn't carry
    # a -1 entry.
    n_outliers = 0
    try:
        n_outliers = int((result.doc_topics["topic_id"] == -1).sum())
    except (AttributeError, KeyError, TypeError):
        n_outliers = int(result.topic_keywords.get(-1, {}).get("size", 0))

    fig = go.Figure()
    for display_idx, (tid, info) in enumerate(items, start=1):
        label = _get_label(result, tid)
        size = int(info.get("size", 0))
        keywords = ", ".join(info.get("keywords", [])[:8])
        color = color_map.get(tid, "#1f77b4")
        fig.add_trace(go.Bar(
            x=[f"Topic {display_idx}"],
            y=[size],
            name=f"Topic {display_idx}: {label}",
            marker_color=color,
            hovertemplate=(
                f"<b>Topic {display_idx}</b><br>{label}<br>"
                f"Papers: {size}<br>Top keywords: {keywords}<extra></extra>"
            ),
        ))

    # Subtitle carries the asterisk pointing to the outlier note. The
    # note itself is a tiny grey annotation in the bottom-right corner —
    # present but unobtrusive (one-line footnote vibe, not a callout).
    asterisk = "*" if n_outliers else ""
    fig.update_layout(
        title=dict(
            text=(f"BERTopic — paper counts per topic{asterisk}<br>"
                  f"<sub>{len(items)} topics, sorted by size descending</sub>"),
            x=0.5, xanchor="center",
        ),
        xaxis=dict(
            title="Topic",
            tickangle=-45,
            categoryorder="array",
            categoryarray=[f"Topic {i+1}" for i in range(len(items))],
        ),
        yaxis=dict(title="Number of papers"),
        legend=dict(
            title=dict(text="Topic labels"),
            font=dict(size=11),
            orientation="v",
            x=1.02, y=1.0,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
        ),
        template="plotly_white",
        margin=dict(l=60, r=560, t=80, b=120),
        bargap=0.2,
        width=1600,
        height=900,
        annotations=(
            [
                dict(
                    xref="paper", yref="paper",
                    x=1.0, y=-0.13,
                    xanchor="right", yanchor="bottom",
                    text=f"* {n_outliers} outlier paper{'s' if n_outliers != 1 else ''} excluded",
                    showarrow=False,
                    font=dict(size=10, color="#9a9a9a"),
                ),
            ] if n_outliers else []
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Topic × year heatmap (interactive Plotly)
# ---------------------------------------------------------------------------


def plot_topic_heatmap(
    result: "BERTopicResult",
    corpus: "ProcessedCorpus",
    min_pct_to_label: float = 5.0,
) -> go.Figure:
    """Year × topic heatmap with topics ordered by emergence year.

    Three changes vs the previous version:
      1. Topics ordered by their *emergence year* (first year the topic
         hit >= ``min_pct_to_label`` of the corpus) so the diagonal of the
         heatmap tells the temporal story directly — early topics on the
         left, late topics on the right.
      2. Cell labels suppressed below ``min_pct_to_label``% — keeps the
         eye on the meaningful cells instead of a wall of 0%/1% noise.
      3. ``Viridis`` colorscale (perceptually uniform) so a 30% cell looks
         twice as bright as a 15% cell — the old ``Blues`` scale
         compressed everything above 50% into the same dark shade.
    """
    df = result.doc_topics[result.doc_topics["topic_id"] != -1].copy()
    if df.empty:
        return go.Figure()

    years = sorted(df["year"].dropna().unique())
    topic_ids_unordered = sorted(df["topic_id"].unique())

    # Build the matrix once in raw topic_id order, then reorder columns.
    raw_matrix = []
    for year in years:
        year_docs = df[df["year"] == year]
        total = len(year_docs)
        row = [
            round(100 * len(year_docs[year_docs["topic_id"] == tid]) / total, 1)
            if total > 0 else 0.0
            for tid in topic_ids_unordered
        ]
        raw_matrix.append(row)
    raw_z = np.array(raw_matrix)

    # Order topics by total paper count descending, matching the
    # supervisor-style bar chart so the two viz read consistently. The
    # row at position 0 (= leftmost column) is the largest topic.
    sizes = {
        tid: int(result.topic_keywords.get(tid, {}).get("size", 0))
        for tid in topic_ids_unordered
    }
    order = sorted(
        range(len(topic_ids_unordered)),
        key=lambda i: -sizes.get(topic_ids_unordered[i], 0),
    )
    topic_ids = [topic_ids_unordered[i] for i in order]
    z = raw_z[:, order]
    labels = [
        f"Topic {disp_idx + 1}: {_get_label(result, tid)}"
        for disp_idx, tid in enumerate(topic_ids)
    ]

    # Suppress labels in low-value cells.
    text_grid = np.where(
        z >= min_pct_to_label,
        np.vectorize(lambda v: f"{int(round(v))}%")(z),
        "",
    )

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=labels,
        y=[str(y) for y in years],
        colorscale="Viridis",
        zmin=0,
        zmax=max(50, float(z.max())),  # avoid washing out when max < 50%
        text=text_grid,
        texttemplate="%{text}",
        textfont=dict(size=9, color="white"),
        hovertemplate=(
            "year=%{y}<br>topic=%{x}<br>share=%{z:.1f}%<extra></extra>"
        ),
        colorbar=dict(title="% of year"),
    ))
    fig.update_layout(
        title=(f"BERTopic — topic share by year "
               f"(ordered by topic size, left = largest)"),
        xaxis_title="Topic",
        yaxis_title="Year",
        template="plotly_white",
        height=max(600, len(years) * 18),
        width=max(800, len(topic_ids) * 100),
        xaxis=dict(tickangle=45),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Word cloud grid (static matplotlib)
# ---------------------------------------------------------------------------


def plot_topic_wordcloud_grid(result: "BERTopicResult") -> Any:
    """Grid of word clouds, one per topic. Word size proportional to c-TF-IDF score.

    Returns matplotlib Figure. Excludes the outlier topic (-1).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    topic_ids = sorted(tid for tid in result.topic_keywords if tid != -1)
    n = len(topic_ids)
    if n == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No topics found", ha="center", va="center")
        return fig

    ncols = max(2, math.ceil(math.sqrt(n)))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    color_map = _topic_color_map(result)

    for idx, tid in enumerate(topic_ids):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]

        # c-TF-IDF scores as word frequencies for the word cloud
        topic_words = result.model.get_topic(tid)
        if not topic_words:
            ax.set_visible(False)
            continue

        word_freq = {w: max(score, 0.01) for w, score in topic_words[:20]}
        color = color_map.get(tid, "#888888")

        wc = WordCloud(
            width=400, height=300,
            background_color="white",
            color_func=lambda *args, **kwargs: color,
            max_words=20,
            prefer_horizontal=0.7,
        ).generate_from_frequencies(word_freq)

        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(_get_label(result, tid), fontsize=10, pad=4)
        ax.axis("off")

    # Hide empty subplots
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    fig.suptitle(f"Topic Word Clouds ({n} topics)", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Inter-topic distance map (interactive Plotly)
# ---------------------------------------------------------------------------


def plot_intertopic_distance(result: "BERTopicResult") -> go.Figure:
    """Bubble chart showing inter-topic distances in 2D space.

    Bubble size = topic size. Label = best available label.
    This shows how semantically distinct the topics are from each other.
    """
    topic_ids = sorted(tid for tid in result.topic_keywords if tid != -1)
    if not topic_ids:
        return go.Figure()

    # Compute topic centroids in 2D embedding space
    df = result.doc_topics.copy()
    df["x"] = result.embeddings_2d[:, 0]
    df["y"] = result.embeddings_2d[:, 1]

    centroids = []
    for tid in topic_ids:
        sub = df[df["topic_id"] == tid]
        centroids.append({
            "topic_id": tid,
            "x": sub["x"].mean(),
            "y": sub["y"].mean(),
            "size": len(sub),
            "label": _get_label(result, tid),
        })
    cdf = pd.DataFrame(centroids)
    color_map = _topic_color_map(result)

    # Scale bubble size: min 20, max 60
    size_min, size_max = cdf["size"].min(), cdf["size"].max()
    size_range = max(size_max - size_min, 1)
    cdf["bubble_size"] = 20 + 40 * (cdf["size"] - size_min) / size_range

    fig = go.Figure()
    for _, row in cdf.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["x"]],
            y=[row["y"]],
            mode="markers+text",
            marker=dict(
                size=row["bubble_size"],
                color=color_map.get(row["topic_id"], OUTLIER_COLOR),
                line=dict(width=1, color="white"),
                opacity=0.8,
            ),
            text=[row["label"]],
            textposition="top center",
            textfont=dict(size=9),
            name=row["label"],
            hovertemplate=(
                f"<b>{row['label']}</b><br>"
                f"Papers: {row['size']}<br>"
                f"<extra></extra>"
            ),
        ))

    fig.update_layout(
        title=f"Inter-topic Distance Map ({len(topic_ids)} topics)",
        xaxis_title="UMAP 1 (centroid)",
        yaxis_title="UMAP 2 (centroid)",
        template="plotly_white",
        showlegend=False,
        width=900,
        height=700,
    )
    return fig


# ---------------------------------------------------------------------------
# Save all visualizations
# ---------------------------------------------------------------------------


def plot_topic_hierarchy_from_keywords(
    topic_keywords: dict[int, list[str]],
    topic_counts: dict[int, int] | None = None,
    topn: int = 10,
) -> go.Figure:
    """Hierarchical topic dendrogram computed from topic-word Jaccard distance.

    BERTopic's native ``visualize_hierarchy()`` requires the live fitted
    model. This variant works on the persisted ``topic_keywords.json`` alone,
    so it can be regenerated from any existing run-output folder without
    re-fitting. The trade-off: it uses set-based Jaccard distance over the
    top-N keywords rather than full c-TF-IDF cosine — coarser but
    config-independent.

    Args:
        topic_keywords: ``{topic_id: [w1, w2, ...]}`` for non-outlier topics.
        topic_counts: optional ``{topic_id: n_papers}`` for hover/labels.
        topn: number of words per topic to use for similarity.

    Returns a Plotly Figure with a dendrogram drawn from
    ``scipy.cluster.hierarchy.linkage`` + ``dendrogram`` (Ward linkage).
    """
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    ids = sorted(topic_keywords)
    sets = [set(topic_keywords[t][:topn]) for t in ids]
    n = len(ids)
    if n < 2:
        # Single topic — degenerate, just return an empty figure with a note.
        fig = go.Figure()
        fig.add_annotation(text="Hierarchy needs ≥ 2 topics", showarrow=False)
        return fig

    # Jaccard distance matrix
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            inter = len(sets[i] & sets[j])
            union = len(sets[i] | sets[j]) or 1
            d = 1.0 - (inter / union)
            dist[i, j] = dist[j, i] = d

    Z = linkage(squareform(dist, checks=False), method="average")
    labels = [
        f"T{t}: " + ", ".join(topic_keywords[t][:3])
        + (f" ({topic_counts[t]})" if topic_counts and t in topic_counts else "")
        for t in ids
    ]
    den = dendrogram(Z, labels=labels, no_plot=True, orientation="left")

    # Convert scipy's traces to a Plotly line plot manually so we can style
    # them and ship a single HTML.
    fig = go.Figure()
    for xs, ys in zip(den["dcoord"], den["icoord"]):
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color="#444", width=1.2),
            hoverinfo="skip", showlegend=False,
        ))
    # ivl preserves leaf order
    leaf_y = list(range(5, 10 * len(den["ivl"]) + 5, 10))
    fig.add_trace(go.Scatter(
        x=[0] * len(leaf_y), y=leaf_y, mode="markers+text",
        text=den["ivl"], textposition="middle right",
        marker=dict(size=6, color="#333"),
        hoverinfo="text", showlegend=False,
    ))
    fig.update_layout(
        title=dict(text="Topic hierarchy (Jaccard on top-10 words, average linkage)",
                   x=0.5, xanchor="center"),
        xaxis=dict(title="Jaccard distance", showgrid=True, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        height=max(400, 22 * n + 100), width=1100,
        template="plotly_white",
        margin=dict(l=40, r=380, t=70, b=50),
    )
    return fig


def plot_topic_paper_bipartite(
    doc_topics: pd.DataFrame,
    topic_keywords: dict[int, list[str]],
    max_papers_per_topic: int = 30,
) -> go.Figure:
    """Bipartite scatter — topics as hub nodes on the left, papers as small
    dots on the right, edges (drawn as faint lines) connecting each paper to
    its assigned topic. Up to ``max_papers_per_topic`` papers per topic to
    keep the figure readable; reproducible via uid sort.

    Useful as an appendix figure: shows the cardinality + concentration of
    each topic at a glance, without claiming any false-precision spatial
    layout. Outlier papers (topic_id == -1) are excluded.

    Args:
        doc_topics: DataFrame with at least ``uid``, ``topic_id``,
                    ``topic_probability``, ``year`` columns.
        topic_keywords: ``{topic_id: [keywords]}``.
        max_papers_per_topic: cap per topic so the figure stays under ~700
                              total dots.
    """
    df = doc_topics[doc_topics["topic_id"] != -1].copy()
    # Deterministic per-topic subsample: top-K papers by topic_probability
    df = (df.sort_values(["topic_id", "topic_probability"], ascending=[True, False])
            .groupby("topic_id")
            .head(max_papers_per_topic))

    topic_ids = sorted(df["topic_id"].unique())
    topic_y = {t: i for i, t in enumerate(topic_ids)}

    fig = go.Figure()

    # Edges first (so dots draw on top)
    for _, r in df.iterrows():
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[topic_y[r["topic_id"]], topic_y[r["topic_id"]] + 0.0],
            mode="lines",
            line=dict(color="rgba(120,120,120,0.10)", width=0.6),
            hoverinfo="skip", showlegend=False,
        ))

    # Paper dots (right column)
    for tid in topic_ids:
        sub = df[df["topic_id"] == tid]
        # Spread papers vertically around the topic's y-level
        ys = np.linspace(topic_y[tid] - 0.35, topic_y[tid] + 0.35, len(sub))
        color = PALETTE[tid % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=[1.0] * len(sub), y=ys, mode="markers",
            marker=dict(size=4, color=color, opacity=0.85),
            hovertext=[f"{u}<br>year={y}<br>p={p:.2f}"
                       for u, y, p in zip(sub["uid"], sub["year"],
                                          sub["topic_probability"])],
            hoverinfo="text",
            name=f"T{tid}",
        ))

    # Topic hub nodes (left column)
    fig.add_trace(go.Scatter(
        x=[0.0] * len(topic_ids),
        y=list(topic_y.values()),
        mode="markers+text",
        marker=dict(size=14,
                    color=[PALETTE[t % len(PALETTE)] for t in topic_ids],
                    line=dict(width=1, color="#333")),
        text=[f"T{t}" for t in topic_ids],
        textposition="middle left",
        hovertext=[", ".join(topic_keywords.get(t, [])[:6])
                   for t in topic_ids],
        hoverinfo="text",
        showlegend=False,
    ))

    fig.update_layout(
        title=dict(text="Topic ↔ paper bipartite (top-30 papers per topic by probability)",
                   x=0.5, xanchor="center"),
        xaxis=dict(showticklabels=False, showgrid=False, range=[-0.15, 1.10]),
        yaxis=dict(showticklabels=False, showgrid=False),
        showlegend=False,
        height=max(400, 28 * len(topic_ids) + 100), width=900,
        template="plotly_white",
        margin=dict(l=60, r=20, t=70, b=20),
    )
    return fig


def save_topic_plots(
    result: "BERTopicResult",
    corpus: "ProcessedCorpus",
) -> None:
    """Save all 5 visualization outputs to result.output_dir."""
    out_dir = result.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Interactive Plotly figures → HTML
    scatter_fig = plot_topic_scatter(result)
    scatter_fig.write_html(str(out_dir / "topic_scatter.html"))
    logger.info("Saved topic_scatter.html")

    bar_fig = plot_topic_barchart(result)
    bar_fig.write_html(str(out_dir / "topic_barchart.html"))
    logger.info("Saved topic_barchart.html")

    heatmap_fig = plot_topic_heatmap(result, corpus)
    heatmap_fig.write_html(str(out_dir / "topic_heatmap.html"))
    logger.info("Saved topic_heatmap.html")

    distance_fig = plot_intertopic_distance(result)
    distance_fig.write_html(str(out_dir / "intertopic_distance.html"))
    logger.info("Saved intertopic_distance.html")

    # Static matplotlib figure → PNG
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wc_fig = plot_topic_wordcloud_grid(result)
    wc_fig.savefig(str(out_dir / "topic_wordclouds.png"), dpi=200, bbox_inches="tight")
    plt.close(wc_fig)
    logger.info("Saved topic_wordclouds.png")


# ---------------------------------------------------------------------------
# Track C — Classical model visualizations (LDA + NMF)
# ---------------------------------------------------------------------------


def plot_coherence_grid(
    lda_scores: dict[int, list[float]],
    nmf_scores: dict[int, list[float]],
    lda_optimal: int | None = None,
    nmf_optimal: int | None = None,
) -> go.Figure:
    """Line chart of c_v coherence vs n_topics for LDA and NMF.

    Each line shows the mean coherence over seeds; shaded band = ±1 std.
    Vertical dashed lines mark each model's optimal n_topics.
    """
    fig = go.Figure()

    def _add_trace(
        scores: dict[int, list[float]],
        name: str,
        color: str,
        dash: str,
        optimal: int | None,
    ) -> None:
        ns = sorted(scores)
        means = [float(np.mean(scores[n])) for n in ns]
        stds = [float(np.std(scores[n])) for n in ns]
        upper = [m + s for m, s in zip(means, stds)]
        lower = [m - s for m, s in zip(means, stds)]

        # Shaded band (fill between upper and lower)
        fig.add_trace(
            go.Scatter(
                x=ns + ns[::-1],
                y=upper + lower[::-1],
                fill="toself",
                fillcolor=color.replace("rgb", "rgba").replace(")", ", 0.15)"),
                line=dict(color="rgba(255,255,255,0)"),
                showlegend=False,
                name=f"{name} ±1 std",
            )
        )
        # Mean line
        opt_coherence = float(np.mean(scores[optimal])) if optimal else None
        annotation_text = (
            f"Optimal {name}: {optimal} topics (c_v={opt_coherence:.3f})"
            if optimal
            else ""
        )
        fig.add_trace(
            go.Scatter(
                x=ns,
                y=means,
                mode="lines+markers",
                name=name,
                line=dict(color=color, dash=dash, width=2),
                marker=dict(size=5),
            )
        )
        if optimal is not None and opt_coherence is not None:
            fig.add_vline(
                x=optimal,
                line_dash="dash",
                line_color=color,
                annotation_text=annotation_text,
                annotation_position="top right",
                annotation_font_size=10,
            )

    _add_trace(lda_scores, "LDA", "rgb(31, 119, 180)", "solid", lda_optimal)
    _add_trace(nmf_scores, "NMF", "rgb(255, 127, 14)", "dash", nmf_optimal)

    fig.update_layout(
        title="Topic count optimization — coherence grid search",
        xaxis_title="Number of topics",
        yaxis_title="c_v coherence (mean ± 1 std over seeds)",
        template="plotly_white",
        legend=dict(x=0.01, y=0.99),
        width=900,
        height=500,
    )
    return fig


def plot_comparison_table(comparison: "ComparisonResult") -> go.Figure:
    """Styled Plotly table comparing LSA, LDA, NMF, and BERTopic coherence.

    Uses multi_metric_table when available (c_v, c_umass, c_npmi, diversity,
    stability). Falls back to the basic coherence_table (c_v only).
    Color-codes each metric column: green = best, red = worst within column.
    """
    # Prefer the richer multi_metric_table if populated
    if not comparison.multi_metric_table.empty:
        return _plot_multi_metric_table(comparison)

    # Fallback: simple c_v-only table (backward-compatible)
    df = comparison.coherence_table.copy()
    df = df.sort_values("coherence_mean", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)
    df["coherence_display"] = df.apply(
        lambda r: f"{r['coherence_mean']:.4f} ± {r['coherence_std']:.4f}", axis=1
    )

    n = len(df)
    palette = ["#d4edda", "#fff3cd", "#f8d7da"]
    cell_colors_coherence = [palette[min(i, len(palette) - 1)] for i in range(n)]

    col_colors = [
        ["#f2f2f2"] * n,
        ["#f2f2f2"] * n,
        cell_colors_coherence,
        ["#f2f2f2"] * n,
        ["#f2f2f2"] * n,
    ]
    fig = go.Figure(
        data=[go.Table(
            header=dict(
                values=["<b>Method</b>", "<b>N topics</b>",
                        "<b>c_v coherence (mean ± std)</b>",
                        "<b>Rank</b>", "<b>Notes</b>"],
                fill_color="#4472c4",
                font=dict(color="white", size=12),
                align="left",
            ),
            cells=dict(
                values=[
                    df["method"].str.upper(),
                    df["n_topics"],
                    df["coherence_display"],
                    df["rank"].astype(str) + " / " + str(n),
                    df["notes"],
                ],
                fill_color=col_colors,
                align="left",
                font=dict(size=11),
                height=30,
            ),
        )]
    )
    fig.update_layout(title="Topic model comparison — c_v coherence", width=950, height=200 + 40 * n)
    return fig


def _plot_multi_metric_table(comparison: "ComparisonResult") -> go.Figure:
    """Internal: render the multi_metric_table as a ranked Plotly table.

    Columns: method, n_topics, c_v, c_umass, c_npmi, diversity, stability.
    Each numeric column is independently color-coded (green = best in column).
    NaN cells (e.g., stability for BERTopic) are rendered as "–".
    """
    import math

    df = comparison.multi_metric_table.copy()

    def _col_colors(series: pd.Series, higher_better: bool = True) -> list[str]:
        """Return per-row hex color from green (best) to red (worst)."""
        palette = ["#d4edda", "#e8f4f8", "#fff3cd", "#fde8d8", "#f8d7da"]
        vals = pd.to_numeric(series, errors="coerce")
        finite = vals.dropna()
        if finite.empty:
            return ["#f2f2f2"] * len(series)
        rank = finite.rank(ascending=not higher_better, method="min")
        n_finite = len(finite)
        colors = []
        for v in vals:
            if pd.isna(v):
                colors.append("#f2f2f2")
            else:
                r = int(rank[vals == v].iloc[0]) - 1  # 0-based
                idx = round(r / max(n_finite - 1, 1) * (len(palette) - 1))
                colors.append(palette[idx])
        return colors

    def _fmt(val: object, fmt: str = ".4f") -> str:
        if val is None:
            return "–"
        try:
            f = float(val)  # type: ignore[arg-type]
            if math.isnan(f):
                return "–"
            return format(f, fmt)
        except (TypeError, ValueError):
            return str(val)

    n = len(df)
    col_colors_matrix = [
        ["#f2f2f2"] * n,                              # method
        ["#f2f2f2"] * n,                              # n_topics
        _col_colors(df["c_v"], higher_better=True),   # c_v: higher better
        _col_colors(df["c_umass"], higher_better=True),  # c_umass: higher (less negative) better
        _col_colors(df["c_npmi"], higher_better=True),   # c_npmi: higher better
        _col_colors(df["diversity"], higher_better=True), # diversity: higher better
        _col_colors(df["stability"], higher_better=True), # stability: higher better
    ]

    fig = go.Figure(
        data=[go.Table(
            header=dict(
                values=[
                    "<b>Method</b>", "<b>N topics</b>",
                    "<b>c_v ↑</b>", "<b>c_umass ↑</b>", "<b>c_npmi ↑</b>",
                    "<b>Diversity ↑</b>", "<b>Stability ↑</b>",
                ],
                fill_color="#4472c4",
                font=dict(color="white", size=11),
                align="center",
            ),
            cells=dict(
                values=[
                    df["method"].str.upper(),
                    df["n_topics"],
                    [_fmt(v) for v in df["c_v"]],
                    [_fmt(v) for v in df["c_umass"]],
                    [_fmt(v) for v in df["c_npmi"]],
                    [_fmt(v) for v in df["diversity"]],
                    [_fmt(v) for v in df["stability"]],
                ],
                fill_color=col_colors_matrix,
                align="center",
                font=dict(size=11),
                height=32,
            ),
        )]
    )
    fig.update_layout(
        title=(
            "Topic model comparison — multi-metric evaluation<br>"
            "<sub>↑ = higher is better for all metrics. "
            "c_umass values are negative (closer to 0 = better). "
            "Stability = N/A for BERTopic (single run).</sub>"
        ),
        width=1050,
        height=220 + 42 * n,
    )
    return fig


def plot_jaccard_heatmap(comparison: "ComparisonResult") -> go.Figure:
    """Heatmap of Jaccard similarity between LDA and BERTopic topic vocabularies.

    Rows = LDA topics (top-3 word label).
    Columns = BERTopic topics (LLM or top-3 word label).
    Annotates cells with Jaccard > 0.3 (meaningful overlaps).
    """
    matrix = comparison.overlap_matrix
    z = matrix.values
    row_labels = list(matrix.index)
    col_labels = list(matrix.columns)

    # Build annotation text: show value only where Jaccard > 0.3
    annotations = []
    for i in range(z.shape[0]):
        row_annot = []
        for j in range(z.shape[1]):
            row_annot.append(f"{z[i,j]:.2f}" if z[i, j] > 0.3 else "")
        annotations.append(row_annot)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=col_labels,
            y=row_labels,
            colorscale="Blues",
            zmin=0,
            zmax=1,
            text=annotations,
            texttemplate="%{text}",
            textfont=dict(size=9),
            colorbar=dict(title="Jaccard"),
        )
    )
    fig.update_layout(
        title="Topic overlap — LDA vs BERTopic (Jaccard similarity of top-10 words)",
        xaxis=dict(title="BERTopic topics", tickfont=dict(size=9), tickangle=-35),
        yaxis=dict(title="LDA topics", tickfont=dict(size=9)),
        template="plotly_white",
        width=1100,
        height=max(400, 35 * len(row_labels) + 150),
    )
    return fig


def plot_classical_wordcloud_grid(
    result: "ClassicalResult",
    max_words: int = 30,
) -> "Any":
    """Matplotlib word cloud grid for LDA or NMF topics.

    Word size is proportional to topic-word weight from topic_word_matrix.
    Same layout as Phase 3 (BERTopic) word cloud grid for visual comparability.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    n_topics = result.n_topics
    cols = min(4, n_topics)
    rows = math.ceil(n_topics / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes_flat = np.array(axes).flatten() if n_topics > 1 else [axes]

    for topic_idx in range(n_topics):
        ax = axes_flat[topic_idx]
        weights = result.topic_word_matrix[topic_idx]
        # Build {word: weight} dict for WordCloud
        word_weights = {
            word: float(weights[i])
            for i, word in enumerate(
                np.argsort(weights)[::-1][:max_words]
            )
            if weights[i] > 0
        }
        # Map indices back to words using top_words list
        top_word_list = result.top_words[topic_idx][:max_words]
        top_weight_list = sorted(weights, reverse=True)[:max_words]
        word_freq = {
            w: float(top_weight_list[i]) + 1e-6
            for i, w in enumerate(top_word_list)
        }

        label = " / ".join(top_word_list[:3])
        color = PALETTE[topic_idx % len(PALETTE)]

        wc = WordCloud(
            width=320,
            height=220,
            background_color="white",
            max_words=max_words,
            color_func=lambda *args, **kwargs: color,
        ).generate_from_frequencies(word_freq)

        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(
            f"Topic {topic_idx}: {label}",
            fontsize=8,
            fontweight="bold",
            pad=3,
        )
        ax.axis("off")

    # Hide unused axes
    for i in range(n_topics, len(axes_flat)):
        axes_flat[i].set_visible(False)

    method_upper = result.method.upper()
    fig.suptitle(
        f"{method_upper} Topic Word Clouds (n={n_topics})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    return fig


def plot_multi_metric_radar(comparison: "ComparisonResult") -> go.Figure:
    """Radar (spider) chart comparing topic models across all metrics.

    Each spoke = one evaluation dimension:
      c_v, c_npmi (both normalized to [0,1] within the comparison set),
      diversity, stability.
    c_umass is excluded from the radar because its negative scale makes
    normalization misleading — it is shown in the table instead.
    Each model = one colored polygon. A model dominating all spokes is the
    empirically strongest choice.
    """
    if comparison.multi_metric_table.empty:
        # Return an empty placeholder if metrics not yet computed
        fig = go.Figure()
        fig.update_layout(title="Multi-metric radar (no data — run compare_all first)")
        return fig

    df = comparison.multi_metric_table.copy()

    # Dimensions for radar (all "higher is better" after normalisation)
    dimensions = ["c_v", "c_npmi", "diversity", "stability"]
    labels = ["c_v coherence", "c_npmi coherence", "Topic diversity", "Topic stability"]

    # Min-max normalise each dimension across models (NaN → 0 for radar)
    df_norm = df.copy()
    for dim in dimensions:
        col = pd.to_numeric(df_norm[dim], errors="coerce")
        col_min, col_max = col.min(), col.max()
        span = col_max - col_min if col_max != col_min else 1.0
        df_norm[dim] = ((col - col_min) / span).fillna(0.0)

    colors = ["#1f78b4", "#33a02c", "#ff7f00", "#e31a1c", "#6a3d9a"]
    fig = go.Figure()

    for idx, row in df_norm.iterrows():
        method = df.loc[idx, "method"].upper()  # type: ignore[index]
        values = [float(row[d]) for d in dimensions]
        values_closed = values + [values[0]]  # close the polygon
        labels_closed = labels + [labels[0]]

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=labels_closed,
            fill="toself",
            opacity=0.25,
            name=method,
            line=dict(color=colors[int(idx) % len(colors)], width=2),  # type: ignore[arg-type]
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickvals=[0.25, 0.5, 0.75, 1.0],
                tickfont=dict(size=9),
            )
        ),
        title=(
            "Multi-metric topic model comparison (normalised per dimension)<br>"
            "<sub>Each axis normalised to [0,1] within comparison set. "
            "c_umass excluded (negative scale). Larger area = better overall.</sub>"
        ),
        showlegend=True,
        legend=dict(x=1.1, y=1.0),
        width=700,
        height=600,
        template="plotly_white",
    )
    return fig


def plot_irbo_heatmap(comparison: "ComparisonResult") -> go.Figure:
    """Heatmap of IRBO (rank-sensitive) similarity: NMF topics × BERTopic topics.

    Complements the Jaccard heatmap by accounting for word ordering within
    topic word lists — high IRBO means not only the same words appear, but
    they appear at the same rank positions. Annotates cells with IRBO > 0.25.
    """
    if comparison.irbo_matrix.empty:
        fig = go.Figure()
        fig.update_layout(title="IRBO heatmap (no data — run compare_all with LSA/NMF first)")
        return fig

    matrix = comparison.irbo_matrix
    z = matrix.values
    row_labels = list(matrix.index)
    col_labels = list(matrix.columns)

    annotations = [
        [f"{z[i, j]:.2f}" if z[i, j] > 0.25 else "" for j in range(z.shape[1])]
        for i in range(z.shape[0])
    ]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=col_labels,
        y=row_labels,
        colorscale="Greens",
        zmin=0,
        zmax=1,
        text=annotations,
        texttemplate="%{text}",
        textfont=dict(size=9),
        colorbar=dict(title="IRBO"),
    ))
    fig.update_layout(
        title=(
            "Topic overlap — NMF vs BERTopic (IRBO, rank-sensitive)<br>"
            "<sub>IRBO weights agreement at shallower ranks more heavily (p=0.9). "
            "Cells > 0.25 annotated. Compare with Jaccard heatmap for unordered overlap.</sub>"
        ),
        xaxis=dict(title="BERTopic topics", tickfont=dict(size=9), tickangle=-35),
        yaxis=dict(title="NMF topics", tickfont=dict(size=9)),
        template="plotly_white",
        width=1100,
        height=max(400, 35 * len(row_labels) + 150),
    )
    return fig


def save_classical_plots(
    nmf: "ClassicalResult",
    lda: "ClassicalResult | None" = None,
    comparison: "ComparisonResult | None" = None,
    output_dir: Path | None = None,
    lsa: "ClassicalResult | None" = None,
) -> None:
    """Save all Track C visualization outputs to output_dir.

    NMF is the production deterministic anchor and always required. LDA and
    LSA are optional and skipped when None (gated by
    ``config/models/classical.yaml::enabled_methods`` and the pipeline's
    ``--research-classical`` override).

    When ``comparison`` is None, only single-method outputs (coherence grid,
    word-cloud grids) are written; cross-model comparison plots are skipped.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if output_dir is None:
        raise ValueError("output_dir is required")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Combined LDA+NMF coherence grid only when both ran (LSA excluded — different scale).
    # When LDA is skipped (production NMF-only mode), the per-method coherence
    # CSV (coherence_grid_nmf.csv) is the single source of truth.
    if lda is not None:
        lda_opt = lda.n_topics
        nmf_opt = nmf.n_topics
        coh_fig = plot_coherence_grid(
            lda.coherence_scores, nmf.coherence_scores, lda_opt, nmf_opt
        )
        coh_fig.write_html(str(output_dir / "coherence_grid.html"))
        logger.info("Saved coherence_grid.html")

    if comparison is not None:
        # Multi-metric comparison table (uses multi_metric_table if available)
        cmp_fig = plot_comparison_table(comparison)
        cmp_fig.write_html(str(output_dir / "comparison_table.html"))
        logger.info("Saved comparison_table.html")

        # Multi-metric radar chart
        if not comparison.multi_metric_table.empty:
            radar_fig = plot_multi_metric_radar(comparison)
            radar_fig.write_html(str(output_dir / "multi_metric_radar.html"))
            logger.info("Saved multi_metric_radar.html")

        # Jaccard heatmap (LDA × BERTopic, unordered)
        jac_fig = plot_jaccard_heatmap(comparison)
        jac_fig.write_html(str(output_dir / "jaccard_heatmap.html"))
        logger.info("Saved jaccard_heatmap.html")

        # IRBO heatmap (NMF × BERTopic, rank-sensitive)
        if not comparison.irbo_matrix.empty:
            irbo_fig = plot_irbo_heatmap(comparison)
            irbo_fig.write_html(str(output_dir / "irbo_heatmap.html"))
            logger.info("Saved irbo_heatmap.html")

    # Word cloud grids — per-method, only for methods that ran.
    results_for_wc = []
    if lsa is not None:
        results_for_wc.append(lsa)
    if lda is not None:
        results_for_wc.append(lda)
    results_for_wc.append(nmf)

    for result in results_for_wc:
        wc_fig = plot_classical_wordcloud_grid(result)
        wc_fig.savefig(
            str(output_dir / f"{result.method}_wordclouds.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(wc_fig)
        logger.info("Saved %s_wordclouds.png", result.method)
