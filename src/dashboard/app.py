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

# ---- macOS fork-safety: defense-in-depth, applied BEFORE every other import -
# Crash signature on macOS arm64:
#   *** multi-threaded process forked ***
#   crashed on child side of fork pre-exec
#   Thread 0: libnetworkextension's atfork handler ->
#             nw_settings_child_has_forked -> NEFlowDirectorDestroy ->
#             _os_log_preferences_refresh -> SEGV
# Triggered when ANY subprocess.Popen() call is made by a library that
# was imported into a CoreFoundation/Network-initialized parent process.
# `sentence_transformers`, `transformers`, `huggingface_hub`, even the
# Streamlit file watcher in some configurations, all do this during
# their own init / first-use.
#
# Four-layer defense, applied in order so each layer is in place before
# the next thing that needs it runs:
#
#   1. faulthandler.enable() — convert any future segfault into a Python
#      traceback so the next bug is debuggable, not a crash dump.
#   2. sys.path bootstrap — make `from src...` resolvable regardless of
#      how Streamlit was launched.
#   3. `from src import _fork_safety` — MUST be the first src.* import
#      (and the first heavy import overall, before streamlit even). It
#      monkey-patches subprocess.Popen to inject close_fds=False on
#      Darwin so subprocess routes through posix_spawn() instead of
#      fork(); posix_spawn skips the atfork handlers entirely. Also kills
#      HF/transformers telemetry env vars at the source.
#   4. multiprocessing.set_start_method("spawn") — different code path
#      from subprocess; both can crash for the same root reason, so we
#      cover both.
import faulthandler
faulthandler.enable()

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import _fork_safety  # noqa: F401, E402  -- side-effect: patches subprocess

import multiprocessing  # noqa: E402
if multiprocessing.get_start_method(allow_none=True) != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import os  # noqa: E402
# Belt for env vars _fork_safety didn't already set (it covers HF
# telemetry + thread caps; these add the offline + GCD fork-safety
# flags). setdefault so a deliberate override from the shell wins.
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Disable NumPy's runtime SVE / CPU-feature detection. It uses subprocess.run
# at import time, which is exactly the call that crashed in the wild on
# macOS arm64. Belt for the eager-import fix below.
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "SVE")

# ---- main-thread pre-import (CRITICAL on macOS arm64) ------------------------
# Faulthandler trace of the crash we just hit:
#
#   File "subprocess.py", line 1885 in _execute_child
#   File "subprocess.py", line 1026 in __init__
#   File "src/_fork_safety.py", line 99 in _safe_init      ← our patch ran
#   File "subprocess.py", line 548 in run
#   File "numpy/testing/_private/utils.py", line 1247 in check_support_sve
#   File "numpy/testing/_private/utils.py", line 1253 in <module>  ← TOP-LEVEL
#   ...
#   (chain through scipy._lib._array_api, sklearn, sentence_transformers)
#
# Crashed thread: 0x17071f000.  Main thread: 0x1ed2f5e80.  So Streamlit's
# watcher worker thread did the heavy import, and the module-level
# subprocess.run in numpy.testing forked from a non-main thread. On macOS
# any fork() from a non-main thread after CoreFoundation has been
# initialized in the parent invokes libnetworkextension's atfork handler,
# which crashes the child trying to refresh os_log preferences. posix_spawn
# in theory bypasses this — and our patch does force the close_fds=False
# route — but the actual behavior in 3.12.13 on Darwin still ends up
# calling fork() on the worker-thread path.
#
# The fix that ACTUALLY works: pre-import the heavy chain HERE on the main
# thread, BEFORE `import streamlit` starts its event loop. Each import's
# module-level subprocess.run runs once, from the main thread, before any
# worker threads exist. Later imports from Streamlit's worker threads see
# the modules in sys.modules and skip the heavy init.
import numpy.testing       # noqa: E402, F401  -- triggers SVE detection now
import sklearn             # noqa: E402, F401  -- triggers CPU detection now
import scipy.sparse        # noqa: E402, F401
try:                                                                       # noqa: E402
    import sentence_transformers   # noqa: F401
    import transformers            # noqa: F401
except ImportError:
    pass  # the env-check banner below will surface this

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
