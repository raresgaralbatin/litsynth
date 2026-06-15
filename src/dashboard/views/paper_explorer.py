"""Paper explorer — search the index by title/UID/DOI, open the detail modal.

Useful when the user has a specific paper in mind or wants to verify the
modal looks right.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import cache
from src.dashboard.components.paper_modal import open_modal, render_modal_if_open
from src.dashboard.components.run_selector import render_run_selector
from src.dashboard.theme import page_hero


def render() -> None:
    page_hero(
        title="Paper explorer",
        subtitle=(
            "Find a paper by title, UID, or DOI. Click a result to open its detail "
            "modal with cross-method assignments."
        ),
        accent="Search",
    )

    run = render_run_selector()
    if run is None:
        return
    render_modal_if_open(run, "paper_explorer")

    try:
        all_methods = cache.cached_all_methods_table(str(run.path))
    except FileNotFoundError as e:
        st.error(str(e))
        return

    query = st.text_input(
        "Search",
        placeholder="title fragment, DOI, or UID — leave blank to browse all",
    )
    matches = _filter(all_methods, query)

    st.caption(f"{len(matches):,} of {len(all_methods):,} papers")
    if matches.empty:
        st.info("No matches.")
        return

    _render_results(matches.head(100))
    if len(matches) > 100:
        st.caption("… showing first 100. Refine your query to narrow further.")


def _filter(df: pd.DataFrame, query: str) -> pd.DataFrame:
    q = query.strip().lower()
    if not q:
        return df
    mask = pd.Series(False, index=df.index)
    for col in ("uid", "title", "doi", "authors"):
        if col in df.columns:
            mask |= df[col].astype(str).str.lower().str.contains(q, na=False)
    return df[mask]


def _render_results(df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        title = row.get("title") or "(untitled)"
        year = row.get("year")
        cols = st.columns([5, 1])
        with cols[0]:
            yr = f" ({int(year)})" if pd.notna(year) else ""
            st.markdown(f"**{title}**{yr}")
            sub_bits = []
            if isinstance(row.get("authors"), str) and row["authors"]:
                sub_bits.append(row["authors"])
            if isinstance(row.get("doi"), str) and row["doi"]:
                sub_bits.append(f"DOI: {row['doi']}")
            if sub_bits:
                st.caption(" · ".join(sub_bits))
        with cols[1]:
            if st.button("Detail →", key=f"explorer_{row['uid']}"):
                open_modal(row["uid"], "paper_explorer")
                st.rerun()
        st.divider()
