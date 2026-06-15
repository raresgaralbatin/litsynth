"""Overview page — landing page that orients the tool user.

Sections:
  1. What this tool does (one-paragraph framing)
  2. Current run summary (uses RunInfo + run_summary.json)
  3. Headline numbers per track (BERTopic K, NMF K, etc.)
  4. Innovation tracks status (consensus + drift summary if available)
  5. How to swap in your own corpus
"""

from __future__ import annotations

import streamlit as st

from src.dashboard import cache
from src.dashboard.components.metric_strip import render_metric_strip
from src.dashboard.components.paper_modal import render_modal_if_open
from src.dashboard.components.run_selector import render_run_selector
from src.dashboard.theme import page_hero, section_header


def render() -> None:
    page_hero(
        title="Computational research-synthesis pipeline",
        subtitle=(
            "Open-source, multi-method topic modelling + cross-method consensus "
            "+ semantic drift + retrieval-augmented Q&A. Replicates and extends "
            "Wilden et al. (2018) on any corpus."
        ),
        accent="Overview",
    )

    run = render_run_selector()
    if run is None:
        st.info(
            "No runs yet on disk. After running the pipeline on your corpus, "
            "every page in this dashboard will populate automatically. See "
            "the README for the two install paths."
        )
        _render_how_to_swap_corpus()
        return

    render_modal_if_open(run, "overview")

    # ---- run summary -----------------------------------------------------
    section_header(
        f"Current run · {run.run_id}",
        subtitle=run.label or None,
    )

    cols = []
    if run.n_papers is not None:
        cols.append(("Papers", f"{run.n_papers:,}"))
    if run.year_min is not None and run.year_max is not None:
        cols.append(("Year range", f"{run.year_min}–{run.year_max}"))
    cols.append(("Production tracks", str(len(run.production_tracks_available))))
    cols.append(("Innovation tracks", "Yes" if run.has_innovation_tracks else "—"))
    render_metric_strip(cols)

    # ---- per-track headlines --------------------------------------------
    st.divider()
    st.markdown("### Tracks on disk")
    _render_track_headlines(run)

    if run.has_innovation_tracks:
        st.divider()
        st.markdown("### Innovation tracks")
        _render_innovation_headlines(run)

    # ---- bottom: how to swap corpus -------------------------------------
    st.divider()
    _render_how_to_swap_corpus()


def _render_track_headlines(run) -> None:
    cols = st.columns(3)

    with cols[0]:
        st.markdown("**Cooccurrence (Track A)**")
        if run.has_cooccurrence:
            try:
                summary = cache.cached_cooccurrence_summary(str(run.path))
                n_communities = len(summary)
                st.metric("Communities", n_communities)
            except FileNotFoundError as e:
                st.warning(str(e))
        else:
            st.caption("not yet run")

    with cols[1]:
        st.markdown("**BERTopic (Track B)**")
        if run.has_bertopic:
            try:
                info = cache.cached_bertopic_topic_info(str(run.path))
                k = (info["Topic"].astype(int) >= 0).sum()
                st.metric("Topics (K)", int(k))
                outliers = info.loc[info["Topic"] == -1, "Count"]
                if not outliers.empty:
                    st.caption(f"+ {int(outliers.iloc[0])} outlier papers")
            except FileNotFoundError as e:
                st.warning(str(e))
        else:
            st.caption("not yet run")

    with cols[2]:
        st.markdown("**Classical (Track C)**")
        if run.has_classical:
            for method in ("nmf", "lda", "lsa"):
                try:
                    words = cache.cached_classical_topic_words(str(run.path), method)
                    st.caption(f"{method.upper()}: K = {len(words)}")
                except FileNotFoundError:
                    pass
        else:
            st.caption("not yet run")


def _render_innovation_headlines(run) -> None:
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Cross-method consensus (Track E)**")
        if run.has_consensus:
            try:
                summary = cache.cached_consensus_summary(str(run.path))
                k_hard = summary.get("hard", {}).get("k_auto")
                k_soft = summary.get("soft", {}).get("k_auto")
                n_boundary = summary.get("boundary", {}).get("n_boundary")
                items = []
                if k_hard is not None:
                    items.append(("K (hard)", str(k_hard)))
                if k_soft is not None:
                    items.append(("K (soft)", str(k_soft)))
                if n_boundary is not None:
                    items.append(("Boundary papers", str(n_boundary)))
                render_metric_strip(items)
                ami = summary.get("pairwise_ami", {}).get("mean_off_diagonal")
                if ami is not None:
                    st.caption(f"Mean pairwise AMI: {ami:.3f}")
            except FileNotFoundError as e:
                st.warning(str(e))
        else:
            st.caption("not yet run — see `src/text_mining/consensus.py`")

    with cols[1]:
        st.markdown("**Semantic drift (Track F)**")
        if run.has_drift:
            try:
                summary = cache.cached_drift_summary(str(run.path))
                seed = summary.get("seed_concept", "")
                bins = summary.get("bin_labels", [])
                a_section = summary.get("approach_a") or {}
                items = [("Concept", f"`{seed}`")] if seed else []
                if bins:
                    items.append(("Bins", str(len(bins))))
                max_drift = a_section.get("max_drift_from_first")
                if max_drift is not None:
                    items.append(("Max drift", f"{max_drift:.3f}"))
                render_metric_strip(items)
            except FileNotFoundError as e:
                st.warning(str(e))
        else:
            st.caption("not yet run — see `src/text_mining/drift.py`")


def _render_how_to_swap_corpus() -> None:
    with st.expander("How to apply this pipeline to your own corpus", expanded=False):
        st.markdown(
            """
            1. **Drop your raw corpus** into `data/raw/`.
            2. **Tell the loader how to read it** — copy `config/sources/scopus.yaml`
               to `config/sources/my_source.yaml` and update column mappings.
            3. **Tell the pipeline which focal paper and corpus** — copy
               `config/base.yaml` to `config/my_focal_paper.yaml` and point at
               your raw file.
            4. **Run the pipeline**:
               ```
               python scripts/run_pipeline.py --dataset my_focal_paper
               ```
            5. **Refresh this dashboard** — your new run will appear in the
               sidebar selector.

            See README §"Path F — Apply the pipeline to your own corpus" for
            the full walkthrough.
            """
        )
