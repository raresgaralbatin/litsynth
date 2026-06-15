"""Run selector — top-of-sidebar dropdown for switching between runs.

Auto-selects the only run if there's just one; shows a friendly empty-state
if none are found ("Run `python scripts/run_pipeline.py --dataset ...` first").
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.dashboard import state
from src.dashboard.cache import cached_registry
from src.dashboard.utils.discovery import CorpusRegistry, RunInfo


def render_run_selector(outputs_root: Path = Path("data/outputs")) -> RunInfo | None:
    """Render the sidebar run selector. Returns the chosen RunInfo or None."""
    registry: CorpusRegistry = cached_registry(str(outputs_root))

    with st.sidebar:
        st.subheader("Run")
        if registry.is_empty:
            st.warning(
                "No runs found in `data/outputs/`. Run the pipeline first:\n\n"
                "```\npython scripts/run_pipeline.py --dataset flow\n```"
            )
            return None

        options = list(registry.runs)
        current = state.get_current_run_id()
        default_idx = 0
        for i, r in enumerate(options):
            if r.run_id == current:
                default_idx = i
                break

        chosen = st.selectbox(
            "Select run",
            options=options,
            format_func=lambda r: r.display_name,
            index=default_idx,
            key="run_selector_widget",
        )
        if chosen.run_id != current:
            state.set_current_run_id(chosen.run_id)

        # Compact metadata strip
        cols = st.columns(2)
        if chosen.n_papers is not None:
            cols[0].metric("Papers", f"{chosen.n_papers:,}")
        if chosen.year_min is not None and chosen.year_max is not None:
            cols[1].metric("Year range", f"{chosen.year_min}–{chosen.year_max}")

        # Track availability badges
        st.caption("Tracks on disk:")
        badges = []
        for name, present in [
            ("BERTopic", chosen.has_bertopic),
            ("Classical", chosen.has_classical),
            ("Cooccurrence", chosen.has_cooccurrence),
            ("Consensus", chosen.has_consensus),
            ("Drift", chosen.has_drift),
        ]:
            icon = "✅" if present else "—"
            badges.append(f"{icon} {name}")
        st.markdown("  ·  ".join(badges))

        if chosen.bertopic_variants or chosen.cooccurrence_variants or chosen.classical_variants:
            n_v = (
                len(chosen.bertopic_variants)
                + len(chosen.cooccurrence_variants)
                + len(chosen.classical_variants)
            )
            st.caption(f"📦 {n_v} variant runs available — see Variant Runs page")

    return chosen
