"""Shared paper-detail modal.

Any page can open the modal by setting state.MODAL_PAPER_UID and calling
``render_modal_if_open(run_info)``. Uses Streamlit's ``@st.dialog`` (1.30+).

Shows: title, abstract, authors, year, DOI, BERTopic topic + top words,
cooccurrence community, NMF/LDA topic IDs + labels, consensus cluster +
agreement score (if consensus exists). The component looks up everything
from the all_methods_papers table + per-track summaries.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from src.dashboard import cache, state
from src.dashboard.utils.discovery import RunInfo

logger = logging.getLogger(__name__)


# ---- public API --------------------------------------------------------------


def open_modal(uid: str, opened_on_page: str) -> None:
    """Call this on click; the modal renders on the next rerun.

    ``opened_on_page`` tags which page the modal was triggered from, so
    navigating to a different page can auto-clear it (Streamlit's @st.dialog
    has no on-dismiss callback — without page-scoping, an X-click leaves the
    UID in session state and the dialog re-opens on every subsequent page).
    """
    state.set_modal_paper_uid(uid, opened_on_page=opened_on_page)


def render_modal_if_open(run_info: RunInfo, current_page: str) -> None:
    """Render the dialog if a paper UID is held in session state.

    Pass the page tag so the modal is auto-cleared when the user navigates
    to a different page.
    """
    state.clear_modal_if_page_changed(current_page)
    uid = state.get_modal_paper_uid()
    if not uid:
        return
    _paper_dialog(uid, run_info)


# ---- internal ----------------------------------------------------------------


@st.dialog("Paper detail", width="large")
def _paper_dialog(uid: str, run_info: RunInfo) -> None:
    """Modal body."""
    try:
        all_methods = cache.cached_all_methods_table(str(run_info.path))
    except FileNotFoundError:
        st.error("`all_methods_papers.csv` not found for this run.")
        if st.button("Close"):
            state.clear_modal()
            st.rerun()
        return

    row = all_methods[all_methods["uid"] == uid]
    if row.empty:
        st.error(f"Paper {uid!r} not found in the index.")
        if st.button("Close"):
            state.clear_modal()
            st.rerun()
        return

    p = row.iloc[0]

    # ---- header ----
    title = p.get("title") or "(untitled)"
    st.subheader(title)

    meta_bits: list[str] = []
    if pd.notna(p.get("year")):
        meta_bits.append(f"**{int(p['year'])}**")
    if isinstance(p.get("authors"), str) and p["authors"]:
        meta_bits.append(p["authors"])
    if meta_bits:
        st.markdown(" · ".join(meta_bits))
    if pd.notna(p.get("doi")) and p["doi"]:
        st.markdown(
            f"**DOI:** [{p['doi']}](https://doi.org/{p['doi']})  ·  **UID:** `{p['uid']}`"
        )
    else:
        st.markdown(f"**UID:** `{p['uid']}`")

    # ---- abstract ----
    abstract = _lookup_abstract(uid, run_info)
    if abstract:
        st.markdown("### Abstract")
        st.write(abstract)

    st.divider()

    # ---- method assignments ----
    st.markdown("### Assignment across methods")
    _render_method_assignments(p, run_info)

    # ---- consensus ----
    if run_info.has_consensus:
        st.divider()
        _render_consensus_row(uid, run_info)

    st.divider()
    if st.button("Close", type="secondary"):
        state.clear_modal()
        st.rerun()


def _render_method_assignments(p: pd.Series, run_info: RunInfo) -> None:
    cols = st.columns(2)
    with cols[0]:
        if run_info.has_cooccurrence and "cooc_community" in p and pd.notna(p["cooc_community"]):
            strength = p.get("cooc_strength_pct")
            extra = f" · strength {strength:.0f}%" if pd.notna(strength) else ""
            st.markdown(f"**Cooccurrence**\n\nCommunity: `{p['cooc_community']}`{extra}")
        if run_info.has_classical and "nmf_topic_id" in p and pd.notna(p["nmf_topic_id"]):
            label = p.get("nmf_topic_label", "")
            st.markdown(f"**NMF**\n\nTopic {int(p['nmf_topic_id'])} — {label}")
        if run_info.has_classical and "lsa_topic_id" in p and pd.notna(p["lsa_topic_id"]):
            label = p.get("lsa_topic_label", "")
            st.markdown(f"**LSA**\n\nTopic {int(p['lsa_topic_id'])} — {label}")

    with cols[1]:
        if run_info.has_bertopic and "bertopic_topic_id" in p and pd.notna(p["bertopic_topic_id"]):
            tid = int(p["bertopic_topic_id"])
            label = p.get("bertopic_topic_label", "")
            outlier = " · *outlier*" if p.get("bertopic_is_outlier") else ""
            st.markdown(f"**BERTopic**\n\nTopic {tid} — {label}{outlier}")
            keywords = _top_words_for_bertopic_topic(tid, run_info)
            if keywords:
                st.caption("Top words: " + ", ".join(keywords))
        if run_info.has_classical and "lda_topic_id" in p and pd.notna(p["lda_topic_id"]):
            label = p.get("lda_topic_label", "")
            st.markdown(f"**LDA**\n\nTopic {int(p['lda_topic_id'])} — {label}")


def _render_consensus_row(uid: str, run_info: RunInfo) -> None:
    st.markdown("### Consensus partition")
    try:
        boundary = cache.cached_consensus_boundary_papers(str(run_info.path))
    except FileNotFoundError:
        st.info("Consensus not yet computed — run `scripts/run_consensus.py`.")
        return
    row = boundary[boundary["uid"] == uid]
    if row.empty:
        st.caption("Paper not in the consensus partition (likely filtered out).")
        return
    r = row.iloc[0]
    cluster_id = int(r["consensus_cluster"])
    score = float(r["agreement_score"])
    is_boundary = bool(r["is_boundary"])
    cols = st.columns(3)
    cols[0].metric("Consensus cluster", f"#{cluster_id}")
    cols[1].metric("Agreement", f"{score:.3f}")
    cols[2].metric("Boundary?", "Yes" if is_boundary else "No")


def _lookup_abstract(uid: str, run_info: RunInfo) -> str | None:
    """Best-effort abstract lookup.

    The papers parquet lives at processed_dir / papers_{run_id}.parquet,
    which the standard project layout puts at data/processed/. We infer
    that location from run_info.path; non-standard layouts fall through
    to None so the modal renders without an abstract section rather than
    crashing.
    """
    from src.ingestion.base import ProcessedCorpus

    processed_dir = run_info.path.parent.parent / "processed"
    try:
        corpus = ProcessedCorpus.load(run_info.run_id, processed_dir)
    except (OSError, ValueError) as exc:
        # OSError covers FileNotFoundError + IOError; ValueError covers
        # JSONDecodeError + the integrity checks raised by ProcessedCorpus.load.
        logger.info("Abstract lookup unavailable (%s); modal renders without it.", exc)
        return None
    for p in corpus.papers:
        if p.uid == uid:
            return p.abstract
    return None


def _top_words_for_bertopic_topic(
    topic_id: int, run_info: RunInfo, n: int = 8
) -> list[str]:
    """Pull the top-N keywords for a BERTopic topic id."""
    try:
        kw = cache.cached_bertopic_topic_keywords(str(run_info.path))
    except FileNotFoundError:
        return []
    entry = kw.get(str(topic_id))
    if not entry:
        return []
    keywords = entry["keywords"] if isinstance(entry, dict) else entry
    return list(keywords[:n])
