#!/usr/bin/env bash
# Foolproof Streamlit dashboard launcher for macOS arm64.
#
# Why this script exists
# ----------------------
# On macOS arm64, PyTorch + HuggingFace tokenizers + Streamlit threads
# collide whenever a worker thread calls subprocess.Popen():
#
#   crash signature:
#     EXC_BAD_ACCESS in _pthread_atfork_child_handlers
#     ASI: "*** multi-threaded process forked ***"
#                "crashed on child side of fork pre-exec"
#
# The only fully reliable fix is to set OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
# in the SHELL environment before Python starts. Setting it inside Python
# (in app.py) is too late — CoreFoundation has already been initialized.
#
# This script is the canonical launcher for the supervisor demo. Use it
# in place of `streamlit run src/dashboard/app.py`.
#
# Usage
# -----
#   ./scripts/run_dashboard.sh           # standard launch on :8501
#   ./scripts/run_dashboard.sh --port 8511

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Env vars below MUST be exported before python starts — CoreFoundation
# and libdispatch initialize during Python startup, before any in-Python
# os.environ setdefault can take effect.
#
# Strategy: minimize the parent process's thread count + offline-cache HF
# so no library spawns a worker subprocess at query time. This eliminates
# the fork-after-CF-init crash that the env var alone can't prevent
# (OBJC_DISABLE_INITIALIZE_FORK_SAFETY only silences Apple's assertion,
# it does NOT prevent libdispatch's atfork handler from crashing).

export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export TOKENIZERS_PARALLELISM=false
# Single-threaded everything: torch/numpy/BLAS workers reduce fork risk
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# Cached models only — no network subprocess at first query. The models
# are pre-cached during `pip install` (SPECTER, MiniLM cross-encoder).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Avoid PyTorch picking the experimental MPS backend that may subprocess
# for device detection on Apple Silicon
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Don't write user-site bytecode (small cleanup, also prevents writes
# that could conflict during fork)
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

# Use the project venv unconditionally — Anaconda's Python doesn't have
# the project's deps and crashes on import.
if [ ! -x ".venv312/bin/python" ]; then
  echo "FATAL: .venv312 not found at $PROJECT_ROOT/.venv312" >&2
  echo "       Create it with:  python3.12 -m venv .venv312 && .venv312/bin/pip install -e ." >&2
  exit 1
fi

# Use the Python launcher (scripts/streamlit_launch.py) instead of
# `streamlit run` directly. The launcher pre-imports numpy.testing /
# sklearn / scipy.sparse / sentence_transformers on the actual process
# main thread, then calls streamlit.web.bootstrap.run() programmatically.
# This is required to avoid the macOS arm64 worker-thread fork crash in
# libnetworkextension's atfork handler — `streamlit run` runs the user
# script in a ScriptRunner WORKER thread, so any heavy module that does
# subprocess.run() at import time crashes the fork. See the launcher's
# docstring for the full explanation.
exec .venv312/bin/python scripts/streamlit_launch.py "$@"
