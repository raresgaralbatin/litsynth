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
MODAL_OPENED_ON_PAGE = "modal_opened_on_page"  # page tag where the modal was triggered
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


def get_modal_opened_on_page() -> str | None:
    return st.session_state.get(MODAL_OPENED_ON_PAGE)


def set_modal_paper_uid(uid: str | None, opened_on_page: str | None = None) -> None:
    """Set or clear the modal UID. When setting, record which page opened it
    so navigating to a different page can clear it (Streamlit's @st.dialog has
    no on_close callback, so an X-click or outside-click leaves the UID in
    state; without this scoping the modal would re-open on every other page).
    """
    if uid is None:
        st.session_state.pop(MODAL_PAPER_UID, None)
        st.session_state.pop(MODAL_OPENED_ON_PAGE, None)
    else:
        st.session_state[MODAL_PAPER_UID] = uid
        if opened_on_page is not None:
            st.session_state[MODAL_OPENED_ON_PAGE] = opened_on_page


def clear_modal() -> None:
    set_modal_paper_uid(None)


def clear_modal_if_page_changed(current_page: str) -> None:
    """Clear modal state if it was opened on a different page than ``current_page``.

    Call this at the top of every page render — it's the workaround for
    Streamlit's missing dialog-dismissed event.
    """
    opened_on = get_modal_opened_on_page()
    if opened_on is not None and opened_on != current_page:
        clear_modal()
