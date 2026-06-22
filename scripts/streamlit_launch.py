"""Programmatic Streamlit launcher with main-thread pre-imports.

# Why this file exists

Streamlit's ``streamlit run X`` command starts the web server on its
process main thread and runs the user script ``X`` inside a
**ScriptRunner worker thread** via ``code_to_exec``. Anything imported
at the top of ``X`` runs on that worker thread — not the main thread.

On macOS arm64 some scientific libraries do ``subprocess.run`` at
module import time (the canonical offender is
``numpy.testing._private.utils.check_support_sve`` which runs sysctl
to detect ARM SVE CPU features). When that ``subprocess.run`` is
called from a non-main thread after CoreFoundation/Network has been
initialized in the parent, the fork()'d child crashes in
libnetworkextension's atfork handler with SIGSEGV — every time.

We tried in-app fork-safety (subprocess.Popen monkey-patch +
``multiprocessing.set_start_method("spawn")``) and main-thread
pre-imports inside ``src/dashboard/app.py``. Both failed because
``app.py`` itself is the worker-thread code under
``streamlit run``.

This launcher does the pre-imports in ITS OWN main thread (which IS
the actual process main thread, before any ScriptRunner exists), then
calls ``streamlit.web.bootstrap.run()`` programmatically. By the time
ScriptRunner starts and runs ``app.py``, every heavy module is already
in ``sys.modules``; the worker-thread imports become no-op cache
lookups, no subprocess fires.

# Usage

::

    .venv312/bin/python scripts/streamlit_launch.py

``scripts/run_dashboard.sh`` is updated to invoke this file instead of
``streamlit run`` so the supervisor-facing launcher is unchanged.
"""

from __future__ import annotations

# ===========================================================================
# 0. faulthandler — convert any future segfault into a Python traceback so
#    the next crash is debuggable rather than an opaque dump.
# ===========================================================================
import faulthandler
faulthandler.enable()

# ===========================================================================
# 1. Environment — must be set BEFORE the heavy imports below pick up
#    HF / numpy / transformers env-driven behavior.
# ===========================================================================
import os

os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
# NumPy 2.x ARM SVE detection — instructs NumPy to skip the sysctl probe
# entirely. Belt for the pre-import + subprocess intercept below.
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "SVE")

# Disable HuggingFace + transformers progress bars. tqdm's progress bar
# lazily creates a multiprocessing.RLock for thread-safety; the underlying
# resource_tracker bootstrap uses spawnv_passfds, which on macOS arm64
# crashes in a worker thread the same way the SVE check did. No progress
# bars = no tqdm = no mp.RLock = no resource_tracker = no crash.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("DISABLE_TELEMETRY", "1")

# ===========================================================================
# 2. sys.path bootstrap so `from src import ...` works regardless of cwd.
# ===========================================================================
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ===========================================================================
# 3. Subprocess Popen monkey-patch (forces posix_spawn route on Darwin) +
#    targeted intercept of the SVE-detection sysctl call. Even if some
#    pre-import below decides to call subprocess.run BEFORE we get to it,
#    the intercept short-circuits the most common crash.
# ===========================================================================
from src import _fork_safety  # noqa: F401, E402  -- side-effect: patches Popen

import subprocess  # noqa: E402

_orig_subprocess_run = subprocess.run


def _intercepted_run(cmd, *args, **kwargs):
    # NumPy's ``check_support_sve`` shells out to sysctl asking for the
    # ARM SVE feature. Short-circuit it with a "no SVE" stub so no fork
    # ever happens — completely sidesteps the libnetworkextension crash.
    if isinstance(cmd, (list, tuple)) and len(cmd) >= 1:
        joined = " ".join(str(c) for c in cmd)
        if "sysctl" in str(cmd[0]) and "FEAT_SVE" in joined:
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="0\n", stderr=""
            )
    return _orig_subprocess_run(cmd, *args, **kwargs)


subprocess.run = _intercepted_run

# ===========================================================================
# 4. multiprocessing — use spawn instead of fork.
# ===========================================================================
import multiprocessing  # noqa: E402

if multiprocessing.get_start_method(allow_none=True) != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

# ===========================================================================
# 5. THE MAIN-THREAD PRE-IMPORTS.
#    Every module-level subprocess that any of these libraries do runs
#    HERE, in this launcher's main thread, where it's safe. Once these
#    return, the modules are cached in sys.modules and a later
#    `import numpy.testing` from Streamlit's ScriptRunner worker thread
#    is a cheap dict lookup that triggers no subprocess at all.
# ===========================================================================
print("[launcher] pre-importing heavy modules on main thread...", flush=True)
import numpy           # noqa: F401, E402
import numpy.testing   # noqa: F401, E402  -- THE specific crash trigger
import scipy           # noqa: F401, E402
import scipy.sparse    # noqa: F401, E402
import sklearn         # noqa: F401, E402
import sklearn.utils   # noqa: F401, E402

try:
    import sentence_transformers  # noqa: F401, E402
    import transformers           # noqa: F401, E402
except ImportError as exc:
    print(f"[launcher] sentence_transformers/transformers import failed: {exc}",
          flush=True)
    print("[launcher] dashboard env-check banner will surface the issue", flush=True)

print("[launcher] pre-imports done.", flush=True)

# ===========================================================================
# 5b. Main-thread bootstrap of multiprocessing's resource_tracker + tqdm.
#
#     The just-fixed crash trace showed:
#
#       multiprocessing.util.spawnv_passfds
#       multiprocessing.resource_tracker.ensure_running
#       multiprocessing.synchronize.RLock.__init__
#       tqdm.std.create_mp_lock                      <-- tqdm asks mp for lock
#       transformers.core_model_loading.convert_..   <-- triggered by model load
#
#     tqdm lazily creates a multiprocessing.RLock for thread-safety on its
#     progress bar. mp.RLock construction triggers resource_tracker daemon
#     spawn via spawnv_passfds, which on macOS arm64 fork+exec's even
#     when set_start_method("spawn") is in force (stdlib edge case).
#     From a worker thread that fork crashes libnetworkextension.
#
#     Two defenses applied here:
#
#       a) Construct an mp.RLock ON THE MAIN THREAD now so resource_tracker
#          launches once, from the main thread, before any worker thread
#          exists. Subsequent mp.RLock calls reuse the running tracker.
#       b) Force tqdm to use a threading.RLock instead of an mp.RLock so
#          even if a worker thread does ask tqdm for its lock, no mp call
#          fires.
# ===========================================================================
print("[launcher] bootstrapping mp.resource_tracker on main thread...", flush=True)
import multiprocessing as _mp  # noqa: E402, F811
_RLOCK_BOOTSTRAP = _mp.RLock()  # forces resource_tracker.ensure_running here
del _RLOCK_BOOTSTRAP

print("[launcher] overriding tqdm lock with threading.RLock...", flush=True)
import threading                # noqa: E402
try:
    import tqdm                 # noqa: E402
    tqdm.tqdm.set_lock(threading.RLock())
except ImportError:
    pass

# ===========================================================================
# 6. Launch Streamlit programmatically. Equivalent to:
#       streamlit run src/dashboard/app.py
#           --server.fileWatcherType=none
#           --server.runOnSave=false
#    but staying inside this single Python process so ``sys.modules``
#    survives into the ScriptRunner thread.
# ===========================================================================
import streamlit.web.bootstrap as bootstrap  # noqa: E402

APP_PATH = str(PROJECT_ROOT / "src" / "dashboard" / "app.py")

FLAG_OPTIONS = {
    "server.fileWatcherType": "none",   # disable the watcher entirely
    "server.runOnSave": False,          # no auto-rerun on edits
    "server.headless": True,            # don't auto-open a browser
}

bootstrap.load_config_options(flag_options=FLAG_OPTIONS)
bootstrap.run(
    APP_PATH,
    is_hello=False,
    args=[],
    flag_options=FLAG_OPTIONS,
)
