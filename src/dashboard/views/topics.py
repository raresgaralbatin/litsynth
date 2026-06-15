"""Topics browser — tabs for BERTopic / NMF / LDA / Cooccurrence.

Each tab uses the reusable topic_table component. Tabs with missing tracks
show a clean empty state pointing at the relevant pipeline step.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import cache
from src.dashboard.components.paper_modal import render_modal_if_open
from src.dashboard.components.run_selector import render_run_selector
from src.dashboard.components.topic_table import render_topic_table
from src.dashboard.theme import page_hero


def render() -> None:
    page_hero(
        title="Topics browser",
        subtitle=(
            "Browse topics from each method side by side. Click a topic to drill in; "
            "click a paper to open its detail modal with cross-method assignments."
        ),
        accent="Browse",
    )

    run = render_run_selector()
    if run is None:
        return
    render_modal_if_open(run, "topics")

    tabs = st.tabs(["BERTopic", "NMF", "LDA", "Cooccurrence"])

    with tabs[0]:
        _render_bertopic(run)
    with tabs[1]:
        _render_classical(run, "nmf", "NMF")
    with tabs[2]:
        _render_classical(run, "lda", "LDA")
    with tabs[3]:
        _render_cooccurrence(run)


# ---- BERTopic ----------------------------------------------------------------


def _render_bertopic(run) -> None:
    if not run.has_bertopic:
        st.info("BERTopic has not been run for this corpus yet.")
        return
    try:
        topic_info = cache.cached_bertopic_topic_info(str(run.path))
        topic_keywords = cache.cached_bertopic_topic_keywords(str(run.path))
        doc_topics = cache.cached_bertopic_doc_topics(str(run.path))
        all_methods = cache.cached_all_methods_table(str(run.path))
    except FileNotFoundError as e:
        st.warning(str(e))
        return

    # Add a top-words column from the keywords json
    def _kw(topic_id: int) -> str:
        entry = topic_keywords.get(str(topic_id))
        if not entry:
            return ""
        keywords = entry["keywords"] if isinstance(entry, dict) else entry
        return ", ".join(keywords[:10])

    info_display = topic_info.copy()
    info_display["Top words"] = info_display["Topic"].apply(_kw)

    # Merge titles + authors into the doc_topics for the drilldown
    papers = all_methods[["uid", "title", "authors", "year"]]
    papers_with_topic = doc_topics.merge(papers, on="uid", how="left")

    render_topic_table(
        info_display,
        papers_with_topic,
        page_tag="topics",
        widget_key_suffix="bertopic",
        topic_id_col="Topic",
        paper_topic_col="topic_id",
        top_words_col="Top words",
        label_col="Name",
        count_col="Count",
        label_lookup=lambda t: (topic_keywords.get(str(t)) or {}).get("label_auto"),
    )


# ---- Classical (NMF / LDA) ---------------------------------------------------


def _render_classical(run, method: str, display_name: str) -> None:
    if not run.has_classical:
        st.info(f"Classical ({display_name}) has not been run for this corpus yet.")
        return
    try:
        words_map = cache.cached_classical_topic_words(str(run.path), method)
        doc_topics = cache.cached_classical_doc_topics(str(run.path), method)
        all_methods = cache.cached_all_methods_table(str(run.path))
    except FileNotFoundError as e:
        st.warning(str(e))
        return

    # Build a topic_info-style df from the words json + doc counts.
    # The classical track persists each topic as a dict with 'label' and
    # 'top_words' keys (see src/text_mining/classical.py); older runs might
    # have stored a flat list — handle both shapes defensively.
    counts = doc_topics["topic_id"].value_counts().sort_index()
    rows = []
    for tid_str, entry in words_map.items():
        tid = int(tid_str)
        if isinstance(entry, dict):
            top_words_list = entry.get("top_words", [])
            label = entry.get("label") or f"{display_name} {tid}"
        elif isinstance(entry, list):
            top_words_list = entry
            label = f"{display_name} {tid}"
        else:
            top_words_list = []
            label = f"{display_name} {tid}"
        rows.append({
            "Topic": tid,
            "Count": int(counts.get(tid, 0)),
            "Name": label,
            "Top words": ", ".join(str(w) for w in top_words_list[:10]),
        })
    info_display = pd.DataFrame(rows).sort_values("Topic")

    papers = all_methods[["uid", "title", "authors", "year"]]
    papers_with_topic = doc_topics.merge(papers, on="uid", how="left")

    render_topic_table(
        info_display,
        papers_with_topic,
        page_tag="topics",
        widget_key_suffix=method,
        topic_id_col="Topic",
        paper_topic_col="topic_id",
        top_words_col="Top words",
        label_col="Name",
        count_col="Count",
    )


# ---- Cooccurrence ------------------------------------------------------------


def _render_cooccurrence(run) -> None:
    if not run.has_cooccurrence:
        st.info("Cooccurrence has not been run for this corpus yet.")
        return
    try:
        summary = cache.cached_cooccurrence_summary(str(run.path))
        papers = cache.cached_cooccurrence_papers(str(run.path))
    except FileNotFoundError as e:
        st.warning(str(e))
        return

    rows = []
    for entry in summary:
        rows.append({
            "Topic": int(entry.get("id", -1)),
            "Count": int(entry.get("size", 0)),
            "Name": entry.get("name") or "(unlabelled)",
            "Top words": ", ".join(entry.get("top_concepts", [])[:10]),
        })
    info_df = pd.DataFrame(rows).sort_values("Count", ascending=False)

    papers_with_topic = papers.rename(columns={"primary_community_id": "topic_id"})
    papers_with_topic["topic_id"] = papers_with_topic["topic_id"].fillna(-2).astype(int)

    render_topic_table(
        info_df,
        papers_with_topic,
        page_tag="topics",
        widget_key_suffix="cooccurrence",
        topic_id_col="Topic",
        paper_topic_col="topic_id",
        top_words_col="Top words",
        label_col="Name",
        count_col="Count",
    )
