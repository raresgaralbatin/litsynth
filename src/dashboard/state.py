"""Session-state helpers.

Centralises every key written to ``st.session_state`` so naming conflicts
and typos don't accumulate as more pages are added.
"""

from __future__ import annotations

import streamlit as st


# ---- keys --------------------------------------------------------------------

RUN_ID = "current_run_id"
PROCESSED_DIR = "current_processed_dir"
MODAL_PAPER_UID = "modal_paper_uid"
QA_QUESTION = "qa_question"
QA_LAST_ANSWER = "qa_last_answer"
QA_FILTERS = "qa_filters"


# ---- accessors ---------------------------------------------------------------


def get_current_run_id() -> str | None:
    return st.session_state.get(RUN_ID)


def set_current_run_id(run_id: str) -> None:
    st.session_state[RUN_ID] = run_id


def get_modal_paper_uid() -> str | None:
    return st.session_state.get(MODAL_PAPER_UID)


def set_modal_paper_uid(uid: str | None) -> None:
    if uid is None:
        st.session_state.pop(MODAL_PAPER_UID, None)
    else:
        st.session_state[MODAL_PAPER_UID] = uid


def clear_modal() -> None:
    set_modal_paper_uid(None)
