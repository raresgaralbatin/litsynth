"""Reusable topic-table component.

Renders a sortable table of topics (id, count, label/name, top words) with a
"View papers" expander per topic. The expander shows the per-paper list and
turns each paper into a clickable button that opens the shared paper modal.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from litsynth.dashboard.components.paper_modal import open_modal


def render_topic_table(
    topics_df: pd.DataFrame,
    papers_df: pd.DataFrame,
    page_tag: str,
    widget_key_suffix: str,
    topic_id_col: str = "Topic",
    paper_topic_col: str = "topic_id",
    top_words_col: str | None = None,
    label_col: str | None = None,
    count_col: str = "Count",
    label_lookup: Callable[[int], str | None] | None = None,
) -> None:
    """Render the topic browser.

    ``topics_df`` is the per-topic table (e.g. bertopic/topic_info.csv).
    ``papers_df`` is the per-paper assignment (e.g. bertopic/papers.csv).
    """
    if topics_df.empty:
        st.info("No topics on disk.")
        return

    display_df = topics_df.copy()
    if top_words_col and top_words_col in display_df.columns:
        display_df["Top words"] = display_df[top_words_col].apply(_truncate)
    sort_col = count_col if count_col in display_df.columns else topic_id_col
    display_df = display_df.sort_values(sort_col, ascending=False)

    columns_to_show: list[str] = [topic_id_col]
    if count_col in display_df.columns:
        columns_to_show.append(count_col)
    if label_col and label_col in display_df.columns:
        columns_to_show.append(label_col)
    if "Top words" in display_df.columns:
        columns_to_show.append("Top words")

    st.dataframe(
        display_df[columns_to_show],
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.markdown("### Drill into a topic")
    options = display_df[topic_id_col].astype(int).tolist()
    chosen = st.selectbox(
        "Topic", options=options,
        format_func=lambda t: _format_topic_option(t, label_lookup),
        key=f"topic_drilldown_{page_tag}_{widget_key_suffix}",
    )
    _render_topic_papers(chosen, papers_df, paper_topic_col, page_tag, widget_key_suffix)


def _render_topic_papers(
    topic_id: int,
    papers_df: pd.DataFrame,
    paper_topic_col: str,
    page_tag: str,
    widget_key_suffix: str,
) -> None:
    members = papers_df[papers_df[paper_topic_col] == topic_id]
    if members.empty:
        st.info(f"No papers assigned to topic {topic_id}.")
        return
    st.caption(f"{len(members)} papers in topic {topic_id}")
    # Show up to 50 papers; large lists hurt readability.
    for _, row in members.head(50).iterrows():
        uid = row["uid"]
        title = row.get("title") or "(untitled)"
        year = row.get("year")
        cols = st.columns([5, 1])
        with cols[0]:
            yr = f" ({int(year)})" if pd.notna(year) else ""
            st.markdown(f"**{title}**{yr}")
            authors = row.get("authors")
            if isinstance(authors, str) and authors:
                st.caption(authors)
        with cols[1]:
            if st.button("Detail", key=f"detail_{page_tag}_{widget_key_suffix}_{uid}"):
                open_modal(uid, page_tag)
                st.rerun()
    if len(members) > 50:
        st.caption(f"… and {len(members) - 50} more (use Paper Explorer for full list).")


def _truncate(words: str | list, n: int = 10) -> str:
    """Render top words as a compact comma-separated string."""
    if isinstance(words, list):
        return ", ".join(str(w) for w in words[:n])
    if isinstance(words, str):
        # BERTopic stores top words as a Python list literal in CSV
        return words[:120] + ("…" if len(words) > 120 else "")
    return ""


def _format_topic_option(
    topic_id: int, label_lookup: Callable[[int], str | None] | None
) -> str:
    if label_lookup is None:
        return f"Topic {topic_id}"
    label = label_lookup(topic_id)
    if label:
        return f"Topic {topic_id} — {label}"
    return f"Topic {topic_id}"
