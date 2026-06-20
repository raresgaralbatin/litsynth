"""Per-track data loaders for the dashboard.

All loaders are pure functions returning DataFrames/dicts; Streamlit caching
is applied at the call-site in src/dashboard/cache.py so the loaders
themselves remain importable and unit-testable.

Each loader takes the run directory plus any per-track config; raises
clean exceptions when artefacts are missing so the dashboard can show
'this track has not been run yet' empty states.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# Production tracks
# =============================================================================


def load_papers_index(run_dir: Path) -> pd.DataFrame:
    """Per-paper metadata (uid, title, authors, year, doi)."""
    path = run_dir / "papers_index.csv"
    if not path.exists():
        # Fall back to all_methods_papers.csv which carries the same uid/title/year columns.
        path = run_dir / "all_methods_papers.csv"
    if not path.exists():
        raise FileNotFoundError(f"No paper index found in {run_dir}")
    return pd.read_csv(path)


def load_all_methods_table(run_dir: Path) -> pd.DataFrame:
    """Per-paper × per-method assignment table."""
    path = run_dir / "all_methods_papers.csv"
    if not path.exists():
        raise FileNotFoundError(f"all_methods_papers.csv not in {run_dir}")
    return pd.read_csv(path)


def load_bertopic_topic_info(run_dir: Path, variant: str = "bertopic") -> pd.DataFrame:
    """Topic table from bertopic/topic_info.csv."""
    path = run_dir / variant / "topic_info.csv"
    if not path.exists():
        raise FileNotFoundError(f"topic_info.csv not in {run_dir / variant}")
    df = pd.read_csv(path)
    # Drop the giant Representative_Docs column for display; keep id/count/name/words.
    if "Representative_Docs" in df.columns:
        df = df.drop(columns=["Representative_Docs"])
    return df


def load_bertopic_topic_keywords(run_dir: Path, variant: str = "bertopic") -> dict:
    """topic_id (str) → {label_auto, keywords[list], label_llm}."""
    path = run_dir / variant / "topic_keywords.json"
    if not path.exists():
        raise FileNotFoundError(f"topic_keywords.json not in {run_dir / variant}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_bertopic_doc_topics(run_dir: Path, variant: str = "bertopic") -> pd.DataFrame:
    """Per-paper BERTopic assignment with topic_probability and is_outlier."""
    path = run_dir / variant / "doc_topics.parquet"
    if not path.exists():
        raise FileNotFoundError(f"doc_topics.parquet not in {run_dir / variant}")
    return pd.read_parquet(path)


def load_classical_topic_words(
    run_dir: Path, method: str, variant: str = "classical"
) -> dict:
    """Classical track top words per topic. method ∈ {lda, nmf, lsa}."""
    path = run_dir / variant / f"{method}_topic_words.json"
    if not path.exists():
        raise FileNotFoundError(f"{method}_topic_words.json not in {run_dir / variant}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_classical_doc_topics(
    run_dir: Path, method: str, variant: str = "classical"
) -> pd.DataFrame:
    """Per-paper classical assignment."""
    path = run_dir / variant / f"{method}_doc_topics.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{method}_doc_topics.parquet not in {run_dir / variant}")
    return pd.read_parquet(path)


def load_cooccurrence_summary(
    run_dir: Path, variant: str = "cooccurrence"
) -> list[dict]:
    """Community summary list from cooccurrence/community_summary.json."""
    path = run_dir / variant / "community_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"community_summary.json not in {run_dir / variant}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_cooccurrence_papers(
    run_dir: Path, variant: str = "cooccurrence"
) -> pd.DataFrame:
    """Per-paper community assignment."""
    path = run_dir / variant / "papers.csv"
    if not path.exists():
        raise FileNotFoundError(f"papers.csv not in {run_dir / variant}")
    return pd.read_csv(path)


# =============================================================================
# Innovation tracks
# =============================================================================


# Consensus + Drift loaders were removed on 2026-06-20 along with the source
# tracks (Idea 1 and Idea 3 from INNOVATION_IDEAS.md). The supervisor-facing
# tool no longer surfaces those analyses; git history preserves the previous
# loader signatures and the on-disk file formats they read.
