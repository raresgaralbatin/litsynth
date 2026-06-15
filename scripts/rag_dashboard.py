"""Streamlit dashboard for the RAG corpus Q&A system.

Launch with:
    streamlit run scripts/rag_dashboard.py

The first query loads the retriever (~1-3s); subsequent queries are fast.
Mock mode auto-activates if ANTHROPIC_API_KEY is unset.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.rag.api import RagAnswer, answer

# ---- page config -------------------------------------------------------------

st.set_page_config(
    page_title="Flow corpus — research synthesis Q&A",
    page_icon="🌊",
    layout="wide",
)

st.title("🌊 Flow corpus — research synthesis Q&A")
st.caption(
    "Ask natural-language questions about the 1,860 papers citing "
    "Csikszentmihalyi (1975). Hybrid retrieval (BM25 + SPECTER + RRF) + "
    "LLM cited-answer synthesis."
)

# ---- sidebar: filters --------------------------------------------------------

with st.sidebar:
    st.header("Filters & config")
    use_year_filter = st.checkbox("Filter by year range")
    year_start, year_end = None, None
    if use_year_filter:
        year_start, year_end = st.slider(
            "Year range", min_value=1975, max_value=2026, value=(2020, 2026)
        )

    topic_filter_str = st.text_input(
        "BERTopic topic IDs (comma-separated, optional)",
        placeholder="e.g. 0,5,12",
        help="Restrict retrieval to specific BERTopic topics. Empty = all topics.",
    )
    topic_ids = None
    if topic_filter_str.strip():
        try:
            topic_ids = [int(t.strip()) for t in topic_filter_str.split(",") if t.strip()]
        except ValueError:
            st.error("Topic IDs must be integers, comma-separated.")
            topic_ids = None

    st.divider()
    config_path = st.text_input("Config path", value="config/rag.yaml")
    run_dir = st.text_input("Run directory", value="data/outputs/4c3f7a8047df")
    processed_dir = st.text_input("Processed directory", value="data/processed")
    run_id = st.text_input("Run ID", value="4c3f7a8047df")

    st.divider()
    save_qa = st.checkbox(
        "Save query+answer to rag_log/", value=True,
        help="Persist each Q+A as a timestamped JSON file for later review.",
    )

# ---- example queries (one-click sidebar) -------------------------------------

EXAMPLES = [
    "How is flow used in virtual reality and gaming?",
    "What are the antecedents of flow in online shopping?",
    "How does flow relate to employee creativity?",
    "What methodological approaches measure flow in tourism contexts?",
    "What is the role of intrinsic motivation in flow experiences?",
]
with st.sidebar:
    st.divider()
    st.subheader("Example queries")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex_{hash(ex)}", use_container_width=True):
            st.session_state["question"] = ex

# ---- main: query input -------------------------------------------------------

question = st.text_area(
    "Your question",
    value=st.session_state.get("question", ""),
    height=80,
    placeholder="e.g. How is flow used in virtual reality and gaming?",
)

cols = st.columns([1, 1, 4])
with cols[0]:
    submit = st.button("Ask", type="primary", use_container_width=True)
with cols[1]:
    clear = st.button("Clear", use_container_width=True)

if clear:
    st.session_state.pop("question", None)
    st.session_state.pop("last_answer", None)
    st.rerun()

# ---- run the query -----------------------------------------------------------


def _run_query(q: str) -> RagAnswer:
    with st.spinner("Retrieving + synthesizing…"):
        return answer(
            q,
            config_path=Path(config_path),
            run_dir=Path(run_dir),
            processed_dir=Path(processed_dir),
            run_id=run_id,
            year_start=year_start,
            year_end=year_end,
            topic_ids=topic_ids,
            save=save_qa,
        )


if submit and question.strip():
    st.session_state["question"] = question
    try:
        result = _run_query(question.strip())
        st.session_state["last_answer"] = result
    except Exception as exc:
        st.error(f"Query failed: {exc}")
        st.exception(exc)

# ---- render last result ------------------------------------------------------

result: RagAnswer | None = st.session_state.get("last_answer")

if result is not None:
    st.divider()
    st.subheader("Answer")

    if result.synthesis.used_mock:
        st.info(
            "**Mock mode active.** Set `ANTHROPIC_API_KEY` and `synthesis.mock=false` "
            "in `config/rag.yaml` for real Claude responses."
        )

    st.markdown(result.synthesis.answer_text)

    if result.synthesis.input_tokens is not None:
        st.caption(
            f"Model: {result.synthesis.model_used} · "
            f"Input tokens: {result.synthesis.input_tokens} · "
            f"Output tokens: {result.synthesis.output_tokens}"
        )

    st.divider()
    st.subheader(f"Ranked papers ({len(result.retrieved)})")
    if result.filters_applied:
        st.caption(f"Filters applied: {result.filters_applied}")

    for i, rp in enumerate(result.retrieved, start=1):
        yr = rp.paper.year if rp.paper.year is not None else "n/a"
        authors = "; ".join(rp.paper.authors[:3])
        if len(rp.paper.authors) > 3:
            authors += ", et al."
        with st.expander(
            f"[{i}] ({yr}) {rp.paper.title or '(untitled)'}",
            expanded=(i <= 3),
        ):
            cols = st.columns([3, 1])
            with cols[0]:
                if authors:
                    st.markdown(f"**Authors:** {authors}")
                if rp.paper.doi:
                    st.markdown(f"**DOI:** [{rp.paper.doi}](https://doi.org/{rp.paper.doi})")
                if rp.paper.bertopic_topic_id is not None:
                    st.caption(f"BERTopic topic: {rp.paper.bertopic_topic_id}")
                st.markdown(f"**Abstract:** {rp.paper.abstract}")
            with cols[1]:
                st.metric("RRF score", f"{rp.rrf_score:.4f}")
                st.caption(
                    f"BM25 rank: {rp.bm25_rank if rp.bm25_rank else '—'}"
                )
                st.caption(
                    f"Dense rank: {rp.dense_rank if rp.dense_rank else '—'}"
                )
