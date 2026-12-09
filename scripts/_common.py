"""Shared helpers for the Phase L / M variant scripts.

Centralises three things that were previously copy-pasted across
``run_bertopic_variant.py``, ``run_nmf_gensim_simple.py``,
``run_cooccurrence_variant.py``, ``benchmark_methods.py``, and
``supervisor_relabel_barchart.py``:

  1. ``DATASET_PRESETS`` — the per-dataset (config, raw-data, source-config,
     loader-type) tuple. Single source of truth so adding a new corpus
     only requires editing one file.
  2. ``BERTOPIC_TUNE_GRID`` — the UMAP × HDBSCAN grid used by the variant
     runner and by ``benchmark_methods.py --tune-per-embedding``. Sharing
     ensures the production variant tuning matches the benchmark tuning
     exactly.
  3. ``resolve_run_id(dataset)`` — derives the canonical 12-char run_id
     from the dataset's loader + config (the same SHA256-based identifier
     ``scripts/run_pipeline.py`` uses), so scripts never hardcode run_ids.

This module deliberately has no dependencies beyond the ``src.*``
package and stdlib + yaml, so importing it is cheap.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Resolve the project root once. Importers don't need to think about cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Dataset presets
# ---------------------------------------------------------------------------

# Tuple format: (config_yaml, raw_data_path, source_config_yaml, loader_type)
# All paths are relative to PROJECT_ROOT.
DATASET_PRESETS: dict[str, tuple[str, str, str, str]] = {
    "flow": (
        "config/base.yaml",
        "data/raw/wos.xls",
        "config/sources/wos.yaml",
        "wos",
    ),
    "wilden": (
        "config/wilden_base.yaml",
        # MUST match scripts/run_wilden_pipeline.py:DATA_PATH exactly —
        # otherwise resolve_run_id() in this module returns a different
        # run_id than the one the driver actually produces, and tools
        # like scripts/cooccurrence_tables.py end up writing to the
        # WRONG run directory. The .xlsx is the consolidated export used
        # by the driver; the older data/raw/wilden_source_enhanced/ tree
        # of 6 .txt files is its raw source and is no longer canonical.
        "data/raw/wilden_march1991.xlsx",
        "config/sources/wos.yaml",
        "wos",
    ),
    "csikszentmihalyi": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
    # Corrected corpus (2026-09-03) — see scripts/run_pipeline.py DATASET_PRESETS
    # for the change list. v1 above is kept so the approved run stays resolvable.
    "csikszentmihalyi_v2": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v2.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
    # v2 + 14 hand-recovered abstracts (2026-09-08); see run_pipeline.py preset.
    "csikszentmihalyi_v3": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v3.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
    # Corrected citation check + dedup key (2026-09-08); see run_pipeline.py preset.
    "csikszentmihalyi_v4": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v4.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
    # Wilden (2018) replication corpus rebuilt from Scopus (2026-09-09): curated by
    # scripts/curate_wilden.py; own models directory via config/wilden_scopus.yaml.
    "wilden_scopus": (
        "config/wilden_scopus.yaml",
        "data/raw/wilden_scopus_curated/wilden_scopus_curated.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
}


def resolve_dataset_paths(dataset: str) -> tuple[Path, Path, Path, str]:
    """Return absolute paths for a dataset preset.

    Returns (config_path, data_path, source_config_path, loader_type).
    Raises KeyError if `dataset` is unknown.
    """
    cfg_rel, data_rel, src_cfg_rel, loader_type = DATASET_PRESETS[dataset]
    return (
        PROJECT_ROOT / cfg_rel,
        PROJECT_ROOT / data_rel,
        PROJECT_ROOT / src_cfg_rel,
        loader_type,
    )


def resolve_run_id(dataset: str) -> tuple[str, Any, Any]:
    """Compute the canonical run_id for a dataset by instantiating the
    appropriate loader, exactly as ``scripts/run_pipeline.py`` does.

    Returns (run_id, settings, corpus_or_None). The settings object is
    returned so callers can use ``settings.paths.data_processed`` without
    re-loading the config.
    """
    from src.config import get_settings, load_source_config

    config_path, data_path, src_cfg_path, loader_type = resolve_dataset_paths(dataset)
    settings = get_settings(config_path)
    source_cfg = load_source_config(src_cfg_path)

    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(source_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(source_cfg, settings)

    run_id = loader.compute_run_id(data_path, src_cfg_path)
    return run_id, settings, loader


# NOTE: ``generate_cooc_supervisor_table`` used to live here as a
# subprocess wrapper around scripts/cooccurrence_tables.py. The logic
# now lives in src/text_mining/community_tables.py and runs inline from
# CooccurrenceResult.save_outputs(), so neither pipeline driver needs a
# separate hook anymore. scripts/cooccurrence_tables.py is kept as a
# thin CLI wrapper for ad-hoc regeneration.


# ---------------------------------------------------------------------------
# BERTopic hyperparameter grid (shared by variant runner + benchmark)
# ---------------------------------------------------------------------------

# 24-cell grid scored on c_v × topic_diversity × topic_count_penalty.
# Kept here so ``benchmark_methods.py --tune-per-embedding`` and
# ``run_bertopic_variant.py`` cannot silently diverge.
BERTOPIC_TUNE_GRID: dict[str, list[int]] = {
    "min_cluster_size": [10, 15, 20, 25],
    "n_neighbors":      [10, 15, 20, 30, 50],   # 30 and 50 added 2026-09-10: the production
    "min_samples":      [3, 5],                  # cell is n_neighbors=50 (seed-sweep evidence)
}
