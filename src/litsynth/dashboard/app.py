"""Streamlit Q&A entry point — supervisor-facing RAG over the corpus.

Renamed from the previous multi-page dashboard (sunset 2026-06-16) to a
single Q&A page on 2026-06-20. The other six pages (Overview, Topics
browser, Cross-method consensus, Semantic drift, Paper explorer,
Variant runs) were deleted because the supervisor-facing tool only
needs the RAG Q&A surface alongside the CLI and Jupyter widget. Git
history preserves the previous multi-page implementation if a future
contributor wants to revive it.

Run with:
    streamlit run src/litsynth/dashboard/app.py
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
#   2. sys.path bootstrap — make `import litsynth` resolvable regardless of
#      how Streamlit was launched.
#   3. `from litsynth import _fork_safety` — MUST be the first litsynth import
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

# Streamlit executes this file as a script, so make the package importable even
# when it is not installed: src/litsynth/dashboard/app.py -> parents[2] == src/.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import multiprocessing  # noqa: E402

from litsynth import _fork_safety  # noqa: F401, E402  -- side-effect: patches subprocess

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
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "SVE")

# NOTE: heavy-module pre-imports (numpy.testing, sklearn, scipy.sparse,
# sentence_transformers, transformers) USED to live here, but Streamlit
# runs this file inside its ScriptRunner WORKER thread, not on the
# process main thread — so a pre-import here would still crash on the
# numpy.testing SVE-detection fork. The pre-imports now happen in
# src/litsynth/dashboard/launch.py BEFORE bootstrap.run() spawns the
# ScriptRunner. ``litsynth dashboard`` calls that launcher.
# By the time this module executes, those modules are already cached
# in sys.modules and any imports below resolve instantly without
# triggering subprocess calls.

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
# `from litsynth.rag import ...`. Failing here makes the cause obvious.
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
        "source .venv/bin/activate\n"
        "litsynth dashboard\n"
        "```\n\n"
        "If the environment is missing packages, install it from the lock file "
        "(docs/getting-started.md):\n\n"
        "```bash\n"
        "pip install -r requirements/lock.txt && pip install --no-deps -e .\n"
        "```"
    )
    st.stop()

# ---- modern theme (Inter font + refined palette + shadcn-style components) --
from litsynth.dashboard.theme import apply_theme  # noqa: E402

apply_theme()

# ---- single-page render ------------------------------------------------------
# No st.navigation — there's only one page. Render Q&A directly.

from litsynth.dashboard.views import qa as qa_page  # noqa: E402

qa_page.render()
