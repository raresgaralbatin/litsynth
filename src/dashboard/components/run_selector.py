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

        # Compact one-line stat strip — replaces the heavy st.metric cards
        # that wrapped/truncated "1984–2026" in the narrow sidebar column.
        # Uses subtle inline markup so the eye reads it as run metadata
        # rather than another widget.
        _render_run_meta_inline(chosen)

        # Track availability — small pill-style chips, single row.
        _render_track_chips(chosen)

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
        track_count = sum([r.has_bertopic, r.has_classical, r.has_cooccurrence])
        return (track_count, r.n_papers or 0)

    best_idx = 0
    best_score: tuple[int, int] = (-1, -1)
    for i, r in enumerate(options):
        s = _score(r)
        if s > best_score:
            best_score = s
            best_idx = i
    return best_idx


def _render_run_meta_inline(run: RunInfo) -> None:
    """Minimal one-line metadata strip: papers · year-range · run_id slug.

    Replaces the previous two-card st.metric layout. The cards were
    visually heavy for the narrow sidebar and truncated the year range
    to "198…" because the column couldn't fit "1984–2026". This inline
    strip uses subdued color + tabular numerics so the numbers read as
    metadata, not headlines.
    """
    parts: list[str] = []
    if run.n_papers is not None:
        parts.append(
            f'<span class="rs-meta-num">{run.n_papers:,}</span>'
            f'<span class="rs-meta-label">papers</span>'
        )
    if run.year_min is not None and run.year_max is not None:
        parts.append(
            f'<span class="rs-meta-num">{run.year_min}–{run.year_max}</span>'
        )
    if not parts:
        return
    st.markdown(
        '<div class="rs-meta-strip">'
        + '<span class="rs-meta-dot">·</span>'.join(parts)
        + '</div>',
        unsafe_allow_html=True,
    )


def _render_track_chips(run: RunInfo) -> None:
    """Render the three production track flags as pill-style chips on one
    row. Each chip has a dot + name; the dot is colored green when the
    track is present on disk and grey when absent. Wraps naturally if the
    sidebar narrows."""
    tracks = [
        ("BERTopic", run.has_bertopic),
        ("Classical", run.has_classical),
        ("Cooccurrence", run.has_cooccurrence),
    ]
    chips = []
    for name, present in tracks:
        dot_class = "rs-chip-dot-on" if present else "rs-chip-dot-off"
        chips.append(
            f'<span class="rs-chip">'
            f'<span class="rs-chip-dot {dot_class}"></span>{name}'
            f'</span>'
        )
    st.markdown(
        '<div class="rs-chip-row">' + "".join(chips) + '</div>',
        unsafe_allow_html=True,
    )
