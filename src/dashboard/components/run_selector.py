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
        default_idx = _pick_default_run_index(options, current)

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
            cols[1].metric("Years", f"{chosen.year_min}–{chosen.year_max}")

        # Track availability — neat two-column grid (no wrap drama)
        st.caption("Tracks on disk")
        _render_track_grid(chosen)

        if chosen.bertopic_variants or chosen.cooccurrence_variants or chosen.classical_variants:
            n_v = (
                len(chosen.bertopic_variants)
                + len(chosen.cooccurrence_variants)
                + len(chosen.classical_variants)
            )
            st.caption(f"📦 {n_v} variant runs available — see Variant Runs page")

    return chosen


# ---- helpers -----------------------------------------------------------------


def _pick_default_run_index(options: list[RunInfo], current_run_id: str | None) -> int:
    """Pick the smartest default: previously-selected if still present, otherwise
    the run with the most analysis tracks (innovation tracks weighted higher).
    Tiebreaker: most papers."""
    if current_run_id is not None:
        for i, r in enumerate(options):
            if r.run_id == current_run_id:
                return i

    def _score(r: RunInfo) -> tuple[int, int]:
        track_count = sum([
            r.has_bertopic, r.has_classical, r.has_cooccurrence,
            2 * r.has_consensus, 2 * r.has_drift,  # weight innovation tracks
        ])
        return (track_count, r.n_papers or 0)

    best_idx = 0
    best_score: tuple[int, int] = (-1, -1)
    for i, r in enumerate(options):
        s = _score(r)
        if s > best_score:
            best_score = s
            best_idx = i
    return best_idx


def _render_track_grid(run: RunInfo) -> None:
    """Render the five track-availability badges as a clean two-column layout
    so they don't wrap unpredictably across the narrow sidebar."""
    rows = [
        [("BERTopic", run.has_bertopic), ("Classical", run.has_classical)],
        [("Cooccurrence", run.has_cooccurrence), ("Consensus", run.has_consensus)],
        [("Drift", run.has_drift), (None, None)],
    ]
    for left, right in rows:
        cols = st.columns(2)
        for col, (name, present) in zip(cols, [left, right]):
            if name is None:
                continue
            icon = "✅" if present else "○"
            with col:
                st.markdown(f"{icon}&nbsp;&nbsp;{name}", unsafe_allow_html=True)
