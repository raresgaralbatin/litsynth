"""Part 5 — Evaluation visualizations.

All functions take pre-computed evaluation objects (no metric computation here)
and return Plotly figures. Saving (HTML + PNG) is handled by the caller or
by save_evaluation_plots().
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

if TYPE_CHECKING:
    from src.evaluation.comparison import ComparisonReport, ModelEvaluation

log = logging.getLogger(__name__)

# Consistent colour palette: one colour per model across all plots
_MODEL_COLORS: dict[str, str] = {
    "bertopic": "#636EFA",
    "lda": "#EF553B",
    "nmf": "#00CC96",
    "lsa": "#AB63FA",
    "cooccurrence": "#FFA15A",
    "llm": "#19D3F3",
}

_METRIC_COLORS: dict[str, str] = {
    "c_v": "#2CA02C",
    "c_npmi": "#1F77B4",
    "u_mass": "#FF7F0E",
}


# ---------------------------------------------------------------------------
# 1. Coherence comparison — grouped bar chart
# ---------------------------------------------------------------------------

def plot_coherence_comparison(
    report: "ComparisonReport",
    highlight_threshold: float = 0.5,
) -> go.Figure:
    """Grouped bar chart: one group per model, one bar per coherence metric.

    Models sorted by composite score (best → worst).
    Error bars: ±1 std from stability where available.
    Horizontal dashed line at highlight_threshold for c_v.

    Args:
        report:              ComparisonReport from ModelComparator.run_all().
        highlight_threshold: c_v value above which a model is "good".

    Returns:
        Plotly Figure.
    """
    rows = []
    model_order = report.ranked_models

    for ev in report.models:
        for metric, res in ev.coherence.items():
            score = res.score if not math.isnan(res.score) else None
            std = ev.stability.std if metric == report.primary_metric else None
            rows.append({
                "Model": ev.descriptor.name,
                "Metric": metric,
                "Score": score,
                "Std": std,
            })

    df = pd.DataFrame(rows)

    fig = px.bar(
        df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        error_y="Std",
        color_discrete_map=_METRIC_COLORS,
        category_orders={"Model": model_order},
        title="Coherence comparison across all topic models",
        labels={"Score": "Coherence score", "Model": "Topic model"},
        template="plotly_white",
    )

    # Horizontal reference line for c_v threshold
    fig.add_hline(
        y=highlight_threshold,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"c_v threshold ({highlight_threshold})",
        annotation_position="bottom right",
    )

    fig.update_layout(
        legend_title="Metric",
        xaxis_tickangle=-20,
        font=dict(size=13),
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Radar chart — model evaluation profile
# ---------------------------------------------------------------------------

def plot_radar_chart(report: "ComparisonReport") -> go.Figure:
    """Radar/spider chart with one trace per model.

    Axes (all normalised to [0,1]):
      coherence   — primary metric score
      stability   — 1 − CV
      diversity   — pairwise Jaccard diversity
      unique_words — proportion unique words
      human       — mean_coherence_rating / 5 (or 0 if no ratings)

    Returns:
        Plotly Figure.
    """
    axes = ["coherence", "stability", "diversity", "unique_words", "human"]
    fig = go.Figure()

    for ev in report.models:
        primary_res = ev.coherence.get(report.primary_metric)
        coh = primary_res.score if primary_res and not math.isnan(primary_res.score) else 0.0
        coh = max(0.0, min(1.0, coh))
        stab = max(0.0, min(1.0, 1.0 - ev.stability.cv))
        div = ev.diversity.pairwise_jaccard_diversity or 0.0
        uniq = ev.diversity.proportion_unique_words
        human = (
            ev.interpretability.mean_coherence_rating / 5.0
            if ev.interpretability.has_human_ratings else 0.0
        )

        values = [coh, stab, div, uniq, human]
        # Close the polygon
        values_closed = values + [values[0]]
        axes_closed = axes + [axes[0]]

        color = _MODEL_COLORS.get(ev.descriptor.name, "#888888")
        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=axes_closed,
            fill="toself",
            name=ev.descriptor.name,
            line_color=color,
            fillcolor=color,
            opacity=0.25,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=10)),
            angularaxis=dict(tickfont=dict(size=12)),
        ),
        title="Model evaluation profile",
        showlegend=True,
        template="plotly_white",
        font=dict(size=13),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Per-topic coherence — horizontal bar chart per model
# ---------------------------------------------------------------------------

def plot_per_topic_coherence(evaluation: "ModelEvaluation", metric: str = "c_v") -> go.Figure:
    """Horizontal bar chart of per-topic coherence for one model.

    Bars are colored on a red-green gradient by score.
    Topic labels (top 3 words) appear on the y-axis.

    Args:
        evaluation: ModelEvaluation for one model.
        metric:     Coherence metric to plot (default "c_v").

    Returns:
        Plotly Figure.
    """
    coh_res = evaluation.coherence.get(metric)
    if coh_res is None or not coh_res.per_topic_scores:
        fig = go.Figure()
        fig.update_layout(title=f"No {metric} per-topic data for {evaluation.descriptor.name}")
        return fig

    topic_words = {}
    try:
        from src.evaluation.coherence import CoherenceEvaluator
        # If we have access to topic words for labels, use them; otherwise use IDs
    except Exception:
        pass

    per_topic = coh_res.per_topic_scores
    topic_ids = sorted(per_topic.keys())
    scores = [per_topic[t] for t in topic_ids]
    labels = [f"Topic {t}" for t in topic_ids]

    # Red → Yellow → Green color scale
    min_s = min(s for s in scores if not math.isnan(s)) if scores else 0
    max_s = max(s for s in scores if not math.isnan(s)) if scores else 1
    span = max_s - min_s or 1e-6
    colors = [
        f"rgba({int(255*(1-(s-min_s)/span))},{int(255*(s-min_s)/span)},0,0.8)"
        for s in scores
    ]

    fig = go.Figure(go.Bar(
        x=scores,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{s:.3f}" for s in scores],
        textposition="outside",
    ))

    fig.update_layout(
        title=f"Per-topic coherence ({metric}) — {evaluation.descriptor.name}",
        xaxis_title=f"{metric} score",
        yaxis_title="Topic",
        template="plotly_white",
        height=max(300, 40 * len(topic_ids)),
        font=dict(size=12),
        yaxis=dict(autorange="reversed"),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Comparison table figure — styled Plotly table
# ---------------------------------------------------------------------------

def plot_comparison_table_figure(report: "ComparisonReport") -> go.Figure:
    """Styled Plotly table with all models × all metrics.

    Composite score column: top third → green, bottom third → red.
    Best-ranked row is bolded.

    Returns:
        Plotly Figure.
    """
    df = report.comparison_table.copy()

    # Column display order
    display_cols = [
        "rank", "model", "n_topics",
        "c_v", "c_npmi", "u_mass",
        "stability_cv", "jaccard_diversity", "unique_words_pct",
        "composite_score",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    df_disp = df[display_cols].fillna("—")

    header_labels = [
        "Rank", "Model", "N Topics",
        "c_v", "c_npmi", "u_mass",
        "Stability CV", "Jaccard Div.", "Unique Words %",
        "Composite",
    ][:len(display_cols)]

    # Color composite score column
    scores = df["composite_score"].astype(float)
    n = len(scores)
    cell_colors: list[list[str]] = []
    for col in display_cols:
        if col == "composite_score":
            col_colors = []
            for i, s in enumerate(scores):
                rank = sorted(scores.tolist(), reverse=True).index(s)
                if rank < n // 3:
                    col_colors.append("#d4edda")   # green — top third
                elif rank >= 2 * n // 3:
                    col_colors.append("#f8d7da")   # red — bottom third
                else:
                    col_colors.append("white")
            cell_colors.append(col_colors)
        else:
            cell_colors.append(["white"] * n)

    fig = go.Figure(go.Table(
        header=dict(
            values=[f"<b>{h}</b>" for h in header_labels],
            fill_color="#4472C4",
            font=dict(color="white", size=12),
            align="center",
        ),
        cells=dict(
            values=[df_disp[c].tolist() for c in display_cols],
            fill_color=cell_colors,
            align="center",
            font=dict(size=11),
        ),
    ))

    fig.update_layout(
        title="Complete model evaluation — all metrics",
        template="plotly_white",
        font=dict(size=12),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Stability box plot
# ---------------------------------------------------------------------------

def plot_stability_boxplot(report: "ComparisonReport") -> go.Figure:
    """Box plot of coherence scores across random seeds.

    For deterministic models (BERTopic, cooccurrence): single point marker
    with label "deterministic". For classical models: box spans seed distribution.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()

    for ev in sorted(report.models, key=lambda e: report.ranked_models.index(e.descriptor.name)):
        name = ev.descriptor.name
        scores = ev.stability.coherence_scores
        color = _MODEL_COLORS.get(name, "#888888")

        if ev.stability.is_deterministic or len(scores) <= 1:
            # Single marker
            y_val = scores[0] if scores else 0.0
            fig.add_trace(go.Scatter(
                x=[name],
                y=[y_val],
                mode="markers+text",
                marker=dict(size=12, color=color, symbol="diamond"),
                text=["deterministic"],
                textposition="top center",
                name=name,
                showlegend=True,
            ))
        else:
            fig.add_trace(go.Box(
                x=[name] * len(scores),
                y=scores,
                name=name,
                marker_color=color,
                boxpoints="all",
                jitter=0.3,
                pointpos=-1.5,
                showlegend=True,
            ))

    fig.update_layout(
        title="Model stability across random seeds",
        xaxis_title="Topic model",
        yaxis_title=f"{report.primary_metric} coherence score",
        template="plotly_white",
        font=dict(size=13),
        showlegend=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Save all evaluation plots
# ---------------------------------------------------------------------------

def save_evaluation_plots(
    report: "ComparisonReport",
    output_dir: Path,
    highlight_threshold: float = 0.5,
) -> None:
    """Generate and save all evaluation plots as HTML + PNG.

    Args:
        report:              ComparisonReport from ModelComparator.run_all().
        output_dir:          data/outputs/{run_id}/evaluation/plots/
        highlight_threshold: Passed to plot_coherence_comparison.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    def _save(fig: go.Figure, name: str) -> None:
        html_path = output_dir / f"{name}.html"
        png_path = output_dir / f"{name}.png"
        fig.write_html(str(html_path))
        try:
            fig.write_image(str(png_path), scale=2)
        except Exception as exc:
            log.warning("Could not write PNG %s (kaleido?): %s", png_path, exc)
        log.info("Saved: %s", html_path.name)

    _save(plot_coherence_comparison(report, highlight_threshold), "coherence_comparison")
    _save(plot_radar_chart(report), "radar_chart")
    _save(plot_comparison_table_figure(report), "comparison_table_figure")
    _save(plot_stability_boxplot(report), "stability_boxplot")

    # Per-topic coherence — one figure per model
    for ev in report.models:
        name = ev.descriptor.name
        fig = plot_per_topic_coherence(ev, metric=report.primary_metric)
        _save(fig, f"per_topic_coherence_{name}")

    log.info("All evaluation plots saved to %s", output_dir)
