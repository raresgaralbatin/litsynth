"""Streamlit Q&A entry point — supervisor-facing RAG over the corpus.

Renamed from the previous multi-page dashboard (sunset 2026-06-16) to a
single Q&A page on 2026-06-20. The other six pages (Overview, Topics
browser, Cross-method consensus, Semantic drift, Paper explorer,
Variant runs) were deleted because the supervisor-facing tool only
needs the RAG Q&A surface alongside the CLI and Jupyter widget. Git
history preserves the previous multi-page implementation if a future
contributor wants to revive it.

Run with:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

# ---- macOS fork-safety + multiprocessing start method (FIRST imports) -------
# On macOS arm64, libdispatch (Grand Central Dispatch) crashes the child
# of any fork() that happens after a Cocoa/Foundation initialization.
# Streamlit + torch + tokenizers all initialize Foundation, then various
# libraries may call subprocess.Popen() from worker threads → SIGSEGV in
# `_pthread_atfork_child_handlers`. The crash report says:
#   "asi": {"CoreFoundation": ["*** multi-threaded process forked ***"]}
#
# Defense in depth:
#   1. Force `multiprocessing` to use spawn (no fork, no libdispatch crash).
#      MUST happen before any other import that may touch multiprocessing.
#   2. Set the env vars below in case Python honours them on init.
#   3. The launcher script (scripts/run_dashboard.sh) sets the same vars
#      AND additional thread-count caps in the shell — those are the ones
#      that actually take effect (these in-Python sets are too late for
#      libraries that read env at C-extension init time).
import multiprocessing
if multiprocessing.get_start_method(allow_none=True) != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import os
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys
from pathlib import Path

# ---- sys.path bootstrap ------------------------------------------------------
# Streamlit's launcher imports this file directly, so the project root is not
# on sys.path unless the package was installed via `pip install -e .`. Add it
# explicitly here so `from src.dashboard...` works whether the user installed
# the project, ran it from inside an Anaconda env, or just invoked
# `streamlit run src/dashboard/app.py` from the repo root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

# ---- page config -------------------------------------------------------------

st.set_page_config(
    page_title="Corpus Q&A — research synthesis",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- environment check -------------------------------------------------------
# If Streamlit was launched from an interpreter that's missing the
# project's runtime deps (a common footgun when the user has Anaconda
# active by default and the venv isn't sourced), surface a SINGLE clear
# error in the Streamlit UI instead of a stack trace at first
# `from src.rag import ...`. Failing here makes the cause obvious.
_MISSING: list[str] = []
for _pkg in ("rank_bm25", "sentence_transformers"):
    try:
        __import__(_pkg)
    except ImportError:
        _MISSING.append(_pkg)
if _MISSING:
    st.error(
        "## Wrong Python environment\n\n"
        f"Missing dependency: **`{', '.join(_MISSING)}`** — this Streamlit "
        f"process is running on `{sys.executable}`, which doesn't have the "
        f"project's RAG dependencies installed.\n\n"
        "**Fix:** launch Streamlit from the project's virtualenv:\n\n"
        "```bash\n"
        "# Make sure the venv is activated first\n"
        "source .venv312/bin/activate\n"
        "streamlit run src/dashboard/app.py\n"
        "```\n\n"
        "Or use the CLI wrapper (auto-uses the right Python):\n\n"
        "```bash\n"
        ".venv312/bin/python -m src.cli dashboard\n"
        "```"
    )
    st.stop()

# ---- modern theme (Inter font + refined palette + shadcn-style components) --
from src.dashboard.theme import apply_theme  # noqa: E402

apply_theme()

# ---- single-page render ------------------------------------------------------
# No st.navigation — there's only one page. Render Q&A directly.

from src.dashboard.views import qa as qa_page  # noqa: E402

qa_page.render()
