"""Cross-method consensus page.

Sections:
  1. Headline metrics (mean AMI, K_auto, n_boundary)
  2. Pairwise AMI heatmap
  3. Dendrograms (hard + soft side-by-side)
  4. Boundary papers with live threshold slider
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import cache
from src.dashboard.components.metric_strip import render_metric_strip
from src.dashboard.components.paper_modal import open_modal, render_modal_if_open
from src.dashboard.components.run_selector import render_run_selector
from src.dashboard.theme import page_hero
from src.visualization.consensus_plots import (
    plot_dendrogram,
    plot_pairwise_ami_heatmap,
)


def render() -> None:
    page_hero(
        title="Cross-method consensus",
        subtitle=(
            "Evidence Accumulation Clustering (Fred & Jain 2005) over the four "
            "production tracks. Reveals 'robust' clusters that survive method choice "
            "and 'boundary' papers that don't fit any single method's partition."
        ),
        accent="Innovation track",
    )

    run = render_run_selector()
    if run is None:
        return
    render_modal_if_open(run, "consensus")

    if not run.has_consensus:
        st.info(
            "Consensus has not been computed for this run yet. To generate it, "
            f"run the snippet below from the project root with run ID `{run.run_id}`."
        )
        st.code(
            "from pathlib import Path\n"
            "from src.text_mining.consensus import (\n"
            "    ConsensusBuilder, ConsensusSettings, save_outputs,\n"
            ")\n"
            "\n"
            "settings = ConsensusSettings.from_yaml(Path('config/models/consensus.yaml'))\n"
            f"run_dir = Path('data/outputs/{run.run_id}')\n"
            "result = ConsensusBuilder(settings, run_dir).build()\n"
            "save_outputs(result, run_dir / 'consensus')",
            language="python",
        )
        return

    try:
        summary = cache.cached_consensus_summary(str(run.path))
        pairwise_ami = cache.cached_consensus_pairwise_ami(str(run.path))
        boundary = cache.cached_consensus_boundary_papers(str(run.path))
    except FileNotFoundError as e:
        st.error(str(e))
        return

    _render_headlines(summary)
    st.divider()
    _render_ami(pairwise_ami)
    st.divider()
    _render_dendrograms(run)
    st.divider()
    _render_boundary_papers(boundary)


def _render_headlines(summary: dict) -> None:
    items = []
    ami = summary.get("pairwise_ami", {})
    if "mean_off_diagonal" in ami:
        items.append(("Mean pairwise AMI", f"{ami['mean_off_diagonal']:.3f}"))
    hard = summary.get("hard", {})
    if "k_auto" in hard:
        items.append(("K (hard, silhouette)", str(hard["k_auto"])))
    soft = summary.get("soft", {})
    if "k_auto" in soft:
        items.append(("K (soft, silhouette)", str(soft["k_auto"])))
    bd = summary.get("boundary", {})
    if "n_boundary" in bd:
        items.append(("Boundary papers", str(bd["n_boundary"])))
    render_metric_strip(items)


def _render_ami(pairwise_ami: pd.DataFrame) -> None:
    st.markdown("### Pairwise method agreement")
    st.caption("Adjusted Mutual Information (Vinh et al. 2010). 1.0 = identical partitions; 0 = independent up to chance.")
    fig = plot_pairwise_ami_heatmap(pairwise_ami)
    st.plotly_chart(fig, width="stretch")


def _render_dendrograms(run) -> None:
    st.markdown("### Hierarchical structure")
    st.caption("Truncated dendrograms of the EAC linkage on 1 − co-association.")
    cols = st.columns(2)
    for col, variant in zip(cols, ("hard", "soft")):
        with col:
            d = cache.cached_consensus_dendrogram(str(run.path), variant)
            if d is None or d.get("linkage_z") is None:
                st.info(f"No {variant} dendrogram on disk.")
                continue
            z = np.array(d["linkage_z"])
            fig = plot_dendrogram(z, variant, truncate_at=50)
            st.plotly_chart(fig, width="stretch")


def _render_boundary_papers(boundary: pd.DataFrame) -> None:
    st.markdown("### Boundary papers — supervisor / domain-expert review pool")
    st.caption(
        "Boundary papers are those whose mean co-association with their assigned "
        "consensus cluster falls below the threshold. Lower threshold = stricter "
        "(fewer flagged); raise to surface more uncertain papers."
    )
    threshold = st.slider(
        "Agreement threshold",
        min_value=0.0, max_value=1.0,
        value=float(boundary.get("agreement_score", pd.Series([0.5])).quantile(0.25)),
        step=0.05,
    )
    flagged = boundary[boundary["agreement_score"] < threshold].copy()
    st.caption(
        f"**{len(flagged)} of {len(boundary)} papers** ({100 * len(flagged) / max(len(boundary), 1):.1f}%) "
        f"fall below threshold {threshold:.2f}."
    )

    # Show top-N by lowest agreement
    top_n = min(50, len(flagged))
    st.markdown(f"#### Lowest-agreement papers (top {top_n})")
    for _, row in flagged.head(top_n).iterrows():
        cols = st.columns([5, 1, 1])
        cols[0].markdown(f"`{row['uid']}` · cluster #{int(row['consensus_cluster'])}")
        cols[1].markdown(f"score = `{row['agreement_score']:.3f}`")
        with cols[2]:
            if st.button("Detail", key=f"boundary_detail_{row['uid']}"):
                open_modal(row["uid"], "consensus")
                st.rerun()

    if len(flagged) > top_n:
        st.caption(f"… and {len(flagged) - top_n} more.")
