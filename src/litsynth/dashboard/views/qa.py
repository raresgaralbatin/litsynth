"""Q&A page — RAG over the active run.

Replaces the former standalone RAG dashboard script. Uses the shared RAG
retriever (cached via @st.cache_resource so it survives across page nav).
Synthesis runs in mock mode if no ANTHROPIC_API_KEY; the UI shows a clear
banner explaining how to enable real Claude.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from litsynth.dashboard import cache, state
from litsynth.dashboard.components.paper_modal import open_modal, render_modal_if_open
from litsynth.dashboard.components.run_selector import render_run_selector
from litsynth.dashboard.utils.discovery import RunInfo
from litsynth.rag.api import RagAnswer
from litsynth.rag.settings import RagSettings
from litsynth.rag.synthesizer import Synthesizer

EXAMPLE_QUERIES = [
    "How is the focal concept used in virtual reality and gaming?",
    "What are the antecedents of flow in online shopping?",
    "How does flow relate to employee creativity?",
    "What methodological approaches measure flow in tourism contexts?",
    "What is the role of intrinsic motivation in flow experiences?",
]

CONFIG_PATH = "config/rag.yaml"


# =============================================================================
# Page entry point
# =============================================================================


def render() -> None:
    """Page entry point."""
    from litsynth.dashboard.theme import page_hero
    page_hero(
        title="Q&A (retrieval-augmented)",
        subtitle=(
            "Ask natural-language questions about the active corpus. Hybrid retrieval "
            "(BM25 + SPECTER + RRF) → LLM cited-answer synthesis. Try the example "
            "queries on the left, then drop in your own."
        ),
        accent="RAG",
    )

    run = render_run_selector()
    if run is None:
        return
    render_modal_if_open(run, "qa")

    if not run.has_bertopic:
        st.warning(
            "Q&A needs cached SPECTER embeddings, which are produced by the "
            "BERTopic track. Run BERTopic first."
        )
        return

    year_start, year_end, topic_ids = _render_sidebar(run)
    question, submit_clicked = _render_main_input()

    if submit_clicked and question.strip():
        _execute_query(question.strip(), run, year_start, year_end, topic_ids)

    result: RagAnswer | None = st.session_state.get(state.QA_LAST_ANSWER)
    if result is not None:
        _render_result(result)


# =============================================================================
# Sidebar + main input — small composable units
# =============================================================================


def _render_sidebar(run: RunInfo) -> tuple[int | None, int | None, list[int] | None]:
    """Render the filter sidebar + example queries. Returns parsed filters."""
    with st.sidebar:
        st.subheader("Filters")
        year_start, year_end = _year_filter(run)
        topic_ids = _topic_filter()
        st.divider()
        st.subheader("Example queries")
        for ex in EXAMPLE_QUERIES:
            if st.button(ex, key=f"ex_{hash(ex)}", width="stretch"):
                # Streamlit holds the text_area's state under its own key
                # ("qa_input_widget"), not under state.QA_QUESTION. Writing
                # only to QA_QUESTION doesn't update the visible widget —
                # we have to assign the widget's own key BEFORE the
                # text_area re-instantiates, then trigger a rerun so the
                # next pass picks up the new value.
                st.session_state[state.QA_QUESTION] = ex
                st.session_state["qa_input_widget"] = ex
                st.rerun()
    return year_start, year_end, topic_ids


def _year_filter(run: RunInfo) -> tuple[int | None, int | None]:
    use_year = st.checkbox("Filter by year range", value=False)
    if not (use_year and run.year_min is not None and run.year_max is not None):
        return None, None
    return st.slider(
        "Year range",
        min_value=run.year_min, max_value=run.year_max,
        value=(max(run.year_min, run.year_max - 6), run.year_max),
    )


def _topic_filter() -> list[int] | None:
    raw = st.text_input(
        "BERTopic topic IDs (comma-separated)",
        help="Restrict retrieval to specific BERTopic topics. Empty = all.",
    )
    return _parse_topic_ids(raw)


def _render_main_input() -> tuple[str, bool]:
    """Main pane: question text area + Ask/Clear buttons. Returns (question, submit)."""
    # Single source of truth for the widget's text: st.session_state
    # ["qa_input_widget"]. We seed it from state.QA_QUESTION on first
    # render only, then let the widget read from its own key. Passing
    # value= AND assigning the key externally (which the example-query
    # buttons do) would trigger Streamlit's "dual-source-of-truth"
    # warning — so we skip the value= argument entirely.
    if "qa_input_widget" not in st.session_state:
        st.session_state["qa_input_widget"] = st.session_state.get(
            state.QA_QUESTION, ""
        )
    question = st.text_area(
        "Your question",
        height=80,
        placeholder="e.g. How is flow used in virtual reality after 2020?",
        key="qa_input_widget",
    )
    cols = st.columns([1, 1, 4])
    submit = cols[0].button("Ask", type="primary", width="stretch")
    if cols[1].button("Clear", width="stretch"):
        st.session_state.pop(state.QA_QUESTION, None)
        st.session_state.pop(state.QA_LAST_ANSWER, None)
        st.rerun()
    return question, submit


# =============================================================================
# Run-the-query
# =============================================================================


def _execute_query(
    question: str,
    run: RunInfo,
    year_start: int | None,
    year_end: int | None,
    topic_ids: list[int] | None,
) -> None:
    """Wrap _ask with a spinner + error trapping; persist result to state."""
    st.session_state[state.QA_QUESTION] = question
    processed_dir = run.path.parent.parent / "processed"
    with st.spinner("Retrieving + synthesizing…"):
        try:
            result = _ask(
                question,
                config_path=CONFIG_PATH,
                run_dir=run.path,
                processed_dir=processed_dir,
                run_id=run.run_id,
                year_start=year_start,
                year_end=year_end,
                topic_ids=topic_ids,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.error(f"Query failed: {exc}")
            st.exception(exc)
            return
    st.session_state[state.QA_LAST_ANSWER] = result


def _ask(
    question: str,
    *,
    config_path: str,
    run_dir: Path,
    processed_dir: Path,
    run_id: str,
    year_start: int | None,
    year_end: int | None,
    topic_ids: list[int] | None,
) -> RagAnswer:
    """Run RAG using the dashboard-cached retriever singleton."""
    settings = RagSettings.from_yaml(Path(config_path))
    retriever = cache.cached_rag_retriever(
        str(run_dir), str(processed_dir), run_id, config_path
    )
    retrieved = retriever.retrieve(
        question, year_start=year_start, year_end=year_end, topic_ids=topic_ids
    )
    synthesizer = Synthesizer(settings)
    synthesis = synthesizer.synthesize(question, retrieved)
    return RagAnswer(
        question=question,
        retrieved=retrieved,
        synthesis=synthesis,
        settings_path=config_path,
        timestamp=datetime.now(UTC).isoformat(),
        filters_applied={
            k: v for k, v in {
                "year_start": year_start, "year_end": year_end, "topic_ids": topic_ids,
            }.items() if v is not None
        },
    )


# =============================================================================
# Render result — split into smaller helpers for low cognitive complexity
# =============================================================================


def _render_result(result: RagAnswer) -> None:
    """Headline answer + ranked papers list."""
    _render_answer_block(result)
    st.divider()
    _render_papers_block(result)


def _render_answer_block(result: RagAnswer) -> None:
    st.divider()
    st.subheader("Answer")
    if result.synthesis.used_mock:
        st.info(
            "**Mock mode active.** Set `ANTHROPIC_API_KEY` and "
            "`synthesis.mock=false` in `config/rag.yaml` for real Claude responses."
        )
    st.markdown(result.synthesis.answer_text)
    if result.synthesis.input_tokens is not None:
        st.caption(
            f"Model: {result.synthesis.model_used} · "
            f"In: {result.synthesis.input_tokens} · Out: {result.synthesis.output_tokens}"
        )


def _render_papers_block(result: RagAnswer) -> None:
    # Header row: paper count + BibTeX export button on the right
    cols = st.columns([3, 1])
    with cols[0]:
        st.subheader(f"Ranked papers ({len(result.retrieved)})")
        if result.filters_applied:
            st.caption(f"Filters applied: {result.filters_applied}")
    with cols[1]:
        # BibTeX export — one-click .bib download for Zotero/Mendeley
        from litsynth.rag.bibtex import to_bibtex
        header = (
            f"Generated by the Streamlit Q&A page on {result.timestamp}\n"
            f"Question: {result.question}\n"
            f"Filters:  {result.filters_applied or '(none)'}"
        )
        bib_text = to_bibtex(result.retrieved, header=header)
        st.download_button(
            label="⬇ BibTeX",
            data=bib_text,
            file_name="retrieved_papers.bib",
            mime="application/x-bibtex",
            help="Download all retrieved papers as a BibTeX file (Zotero / Mendeley compatible).",
            use_container_width=True,
        )

    for i, rp in enumerate(result.retrieved, start=1):
        _render_paper_row(i, rp)


def _render_paper_row(index: int, rp) -> None:
    yr = rp.paper.year if rp.paper.year is not None else "n/a"
    title = rp.paper.title or "(untitled)"
    with st.expander(f"[{index}] ({yr}) {title}", expanded=(index <= 3)):
        cols = st.columns([3, 1])
        with cols[0]:
            _render_paper_meta(rp)
        with cols[1]:
            _render_paper_rank_metrics(rp)


def _render_paper_meta(rp) -> None:
    authors = "; ".join(rp.paper.authors[:3])
    if len(rp.paper.authors) > 3:
        authors += ", et al."
    if authors:
        st.markdown(f"**Authors:** {authors}")
    if rp.paper.doi:
        st.markdown(f"**DOI:** [{rp.paper.doi}](https://doi.org/{rp.paper.doi})")
    if rp.paper.bertopic_topic_id is not None:
        st.caption(f"BERTopic topic: {rp.paper.bertopic_topic_id}")
    # Snippet — most query-relevant sentence from the abstract, highlighted
    # above the full abstract so the user sees the evidence at a glance.
    if rp.top_snippet:
        st.info(f"💡 {rp.top_snippet}")
    st.markdown(f"**Abstract:** {rp.paper.abstract}")


def _render_paper_rank_metrics(rp) -> None:
    # Primary score: rerank when present, RRF otherwise. Show both so the
    # user can see WHY the rerank may have moved this paper up or down.
    if rp.rerank_score is not None:
        st.metric("Rerank score", f"{rp.rerank_score:+.3f}",
                  help="Cross-encoder relevance: higher = more semantically aligned with the query")
        st.caption(f"RRF: {rp.rrf_score:.4f}")
    else:
        st.metric("RRF score", f"{rp.rrf_score:.4f}")
    st.caption(f"BM25 rank: {rp.bm25_rank if rp.bm25_rank else '—'}")
    st.caption(f"Dense rank: {rp.dense_rank if rp.dense_rank else '—'}")
    if st.button("Detail →", key=f"rag_detail_{rp.paper.uid}"):
        open_modal(rp.paper.uid, "qa")
        st.rerun()


# =============================================================================
# Helpers
# =============================================================================


def _parse_topic_ids(s: str) -> list[int] | None:
    if not s.strip():
        return None
    try:
        return [int(t.strip()) for t in s.split(",") if t.strip()]
    except ValueError:
        st.error("Topic IDs must be comma-separated integers.")
        return None
