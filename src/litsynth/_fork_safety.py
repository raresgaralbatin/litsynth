"""Force ``subprocess`` to use ``posix_spawn`` instead of ``fork()`` on macOS.

This module is imported as the FIRST line of ``src/litsynth/rag/__init__.py`` so the
patch is in place before any RAG-path code can trigger a subprocess call.

# Why this exists

Recurring crash on macOS arm64 when a RAG query runs:

    Thread 0 Crashed:
      libsystem_trace.dylib  _os_log_preferences_refresh + 56
      libnetworkextension.dylib  NEFlowDirectorDestroy + 64
      Network  nw_path_release_globals + 164
      Network  nw_settings_child_has_forked() + 296   <-- the smoking gun
      libsystem_pthread.dylib  _pthread_atfork_child_handlers + 76
      libsystem_c.dylib  fork + 112
      _posixsubprocess  do_fork_exec + 68
      ...
      PyImport_ImportModuleLevelObject + 1180         <-- happens during import

Read bottom-up: a Python import (``sentence_transformers``, ``transformers``,
``huggingface_hub``, …) triggers a ``subprocess.Popen`` call as part of its
init (telemetry, git probe, tokenizer compile, …). ``subprocess`` calls
``fork()`` because Python's ``_use_posix_spawn`` decision tree REJECTS
posix_spawn whenever ``close_fds=True`` (the default). The child runs
libnetworkextension's atfork handler, which tries to refresh ``os_log``
preferences, dereferences a stale pointer, and segfaults.

The other mitigations we already ship (``multiprocessing.set_start_method
("spawn")``, ``OBJC_DISABLE_INITIALIZE_FORK_SAFETY``, single-threaded BLAS)
prevent some forks but NOT the ones ``subprocess.Popen`` makes — those use
the C library's ``fork()`` directly, ignoring Python's multiprocessing
config.

# The fix

``posix_spawn`` does NOT invoke atfork handlers — it bypasses the
libnetworkextension cleanup that crashes. To force Python's subprocess to
use it, we have to defeat the ``close_fds=True`` gate. We monkey-patch
``subprocess.Popen.__init__`` to inject ``close_fds=False`` on Darwin
*unless* the caller explicitly passed a value.

# Trade-off

With ``close_fds=False`` the child inherits all file descriptors from the
parent. For our use case (every ``subprocess.Popen`` we make targets a
script we own under ``scripts/`` or an internal model loader) this is fine
— no untrusted code receives a leaky fd. The trade is worth it: a stable
RAG path is more valuable than a defense against an attack scenario that
doesn't exist here.

# When this DOESN'T help

If the crashing call is ``os.fork()`` directly (not via ``subprocess``)
the patch can't intervene. We haven't observed that in our codebase but
note it here so a future debugger doesn't assume this file covers
everything.
"""

from __future__ import annotations

import os
import platform
import subprocess

# ---------------------------------------------------------------------------
# Env-var belt: kills the telemetry/git-probe call sites at the source.
# Set BEFORE the monkey-patch so a library that reads env at import time
# (huggingface_hub does) sees the disabled flags.
# ---------------------------------------------------------------------------
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# ---------------------------------------------------------------------------
# Patch subprocess.Popen on Darwin only — other OSes don't have the bug.
# Idempotent: the sentinel attribute prevents a double-patch if this module
# happens to be imported twice (e.g. via different entry points).
# ---------------------------------------------------------------------------
_DARWIN = platform.system() == "Darwin"
_SENTINEL = "_rag_fork_safety_patched"

if _DARWIN and not getattr(subprocess.Popen, _SENTINEL, False):
    _orig_init = subprocess.Popen.__init__

    def _safe_init(self, *args, **kwargs):
        # Honor an explicit caller choice; otherwise force False so Python
        # can route through posix_spawn (no atfork handlers fired).
        kwargs.setdefault("close_fds", False)
        return _orig_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _safe_init  # type: ignore[method-assign]
    setattr(subprocess.Popen, _SENTINEL, True)


def _patched() -> bool:
    """For tests + observability: confirm the patch is installed."""
    return _DARWIN and getattr(subprocess.Popen, _SENTINEL, False)


__all__ = ["_patched"]
