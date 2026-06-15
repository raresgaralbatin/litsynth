"""Streamlit dashboard entrypoint.

Run with:
    streamlit run src/dashboard/app.py

Or via Docker:
    docker compose up dashboard

Multi-page navigation via the modern ``st.navigation`` API. Each page is a
self-contained module under src/dashboard/pages/ with a ``render()`` entry
point; this file just wires them together.
"""

from __future__ import annotations

import streamlit as st

# ---- page config -------------------------------------------------------------

st.set_page_config(
    page_title="Computational research-synthesis pipeline",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- defer imports until after set_page_config -------------------------------
# (Streamlit complains if set_page_config isn't first.)

from src.dashboard.pages import (  # noqa: E402
    consensus as consensus_page,
    drift as drift_page,
    overview as overview_page,
    paper_explorer as paper_explorer_page,
    qa as qa_page,
    topics as topics_page,
    variants as variants_page,
)


# ---- navigation --------------------------------------------------------------


def _page(label: str, icon: str, render_fn, url_path: str):
    """Wrap a render() function as a Streamlit Page object."""
    return st.Page(render_fn, title=label, icon=icon, url_path=url_path)


pages = [
    _page("Overview", "🏠", overview_page.render, "overview"),
    _page("Topics browser", "🧭", topics_page.render, "topics"),
    _page("Cross-method consensus", "🔗", consensus_page.render, "consensus"),
    _page("Semantic drift", "📈", drift_page.render, "drift"),
    _page("Q&A (RAG)", "💬", qa_page.render, "qa"),
    _page("Paper explorer", "🔍", paper_explorer_page.render, "papers"),
    _page("Variant runs", "📦", variants_page.render, "variants"),
]

nav = st.navigation(pages, position="sidebar")
nav.run()
