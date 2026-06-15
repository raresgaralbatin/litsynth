"""Semantic drift page.

Sections:
  1. Headline metrics (max drift, neighbor stability)
  2. Approach A — drift trajectory line + cosine heatmap
  3. Approach B — neighborhood Jaccard heatmap + neighbor streamgraph
  4. Approach C — per-decade LLM framing summaries (markdown)
"""

from __future__ import annotations

import streamlit as st

from src.dashboard import cache
from src.dashboard.components.metric_strip import render_metric_strip
from src.dashboard.components.paper_modal import render_modal_if_open
from src.dashboard.components.run_selector import render_run_selector
from src.dashboard.theme import page_hero
from src.visualization.drift_plots import (
    plot_centroid_cosine_heatmap,
    plot_centroid_drift_trajectory,
    plot_neighbor_streamgraph,
    plot_neighborhood_jaccard_heatmap,
)


def render() -> None:
    page_hero(
        title="Semantic drift",
        subtitle=(
            "Has your focal concept drifted in meaning over time? Three approaches: "
            "(A) per-bin embedding centroid trajectory, (B) Hamilton et al. 2016 "
            "diachronic Word2Vec neighborhoods, (C) optional LLM framing summaries."
        ),
        accent="Innovation track",
    )

    run = render_run_selector()
    if run is None:
        return
    render_modal_if_open(run, "drift")

    if not run.has_drift:
        st.info(
            "Drift has not been computed for this run yet. To generate it, "
            f"run the snippet below from the project root with run ID `{run.run_id}`."
        )
        st.code(
            "from pathlib import Path\n"
            "from src.text_mining.drift import (\n"
            "    DriftAnalyzer, DriftSettings, save_outputs,\n"
            ")\n"
            "\n"
            "settings = DriftSettings.from_yaml(Path('config/models/drift.yaml'))\n"
            f"run_dir = Path('data/outputs/{run.run_id}')\n"
            f"result = DriftAnalyzer(settings, run_dir, Path('data/processed'), '{run.run_id}').analyze()\n"
            "save_outputs(result, run_dir / 'drift')",
            language="python",
        )
        return

    try:
        summary = cache.cached_drift_summary(str(run.path))
    except FileNotFoundError as e:
        st.error(str(e))
        return

    seed = summary.get("seed_concept", "")
    st.markdown(f"### Concept tracked: `{seed}`")
    _render_headlines(summary)

    st.divider()
    _render_approach_a(run, seed)
    st.divider()
    _render_approach_b(run, seed)
    st.divider()
    _render_approach_c(run)


def _render_headlines(summary: dict) -> None:
    items = []
    bins = summary.get("bin_labels", [])
    if bins:
        items.append(("Bins", str(len(bins))))
    a = summary.get("approach_a") or {}
    if "max_drift_from_first" in a:
        items.append(("Max drift", f"{a['max_drift_from_first']:.3f}"))
        items.append(("Drifted bin", str(a.get("drifted_bin", "—"))))
    b = summary.get("approach_b") or {}
    if "bins_with_word2vec" in b:
        items.append(("Bins with W2V", str(len(b["bins_with_word2vec"]))))
    render_metric_strip(items)


def _render_approach_a(run, seed: str) -> None:
    st.markdown("### Approach A — SPECTER centroid trajectory")
    matrix = cache.cached_drift_centroid_cosine(str(run.path))
    if matrix is None or matrix.empty:
        st.info("Approach A was not computed (no bins met the min-papers threshold).")
        return

    drift_from_first = matrix.iloc[0]
    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(
            plot_centroid_drift_trajectory(drift_from_first, seed),
            width="stretch",
        )
    with cols[1]:
        st.plotly_chart(
            plot_centroid_cosine_heatmap(matrix, seed),
            width="stretch",
        )


def _render_approach_b(run, seed: str) -> None:
    st.markdown("### Approach B — diachronic Word2Vec neighborhoods")
    neighbors_df = cache.cached_drift_neighbors(str(run.path))
    jaccard = cache.cached_drift_jaccard(str(run.path))
    if neighbors_df is None or neighbors_df.empty:
        st.info("Approach B was not computed (no bins met the min-docs threshold).")
        return

    cols = st.columns([2, 1])
    with cols[0]:
        st.plotly_chart(
            plot_neighbor_streamgraph(neighbors_df, seed),
            width="stretch",
        )
    with cols[1]:
        if jaccard is not None and not jaccard.empty:
            st.plotly_chart(
                plot_neighborhood_jaccard_heatmap(jaccard, seed),
                width="stretch",
            )

    with st.expander("Per-bin neighbor lists"):
        for bin_label, group in neighbors_df.groupby("bin"):
            top = group.nsmallest(10, "rank")[["neighbor", "similarity"]]
            st.markdown(f"**{bin_label}**")
            st.dataframe(
                top.round({"similarity": 3}),
                width="stretch",
                hide_index=True,
            )


def _render_approach_c(run) -> None:
    st.markdown("### Approach C — LLM per-decade framing summaries")
    md = cache.cached_drift_llm_summaries(str(run.path))
    if md is None:
        st.info("Approach C was not run. Set `approach_c.mock=false` and export "
                "`ANTHROPIC_API_KEY` to enable real summaries; mock mode produces "
                "templated stubs.")
        return
    st.markdown(md)
