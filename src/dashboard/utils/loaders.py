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


def load_consensus_summary(run_dir: Path) -> dict:
    """Consensus headline numbers from consensus/consensus_summary.json."""
    path = run_dir / "consensus" / "consensus_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"consensus_summary.json not in {run_dir / 'consensus'}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_consensus_pairwise_ami(run_dir: Path) -> pd.DataFrame:
    """Consensus pairwise AMI matrix."""
    path = run_dir / "consensus" / "pairwise_ami.csv"
    if not path.exists():
        raise FileNotFoundError(f"pairwise_ami.csv not in {run_dir / 'consensus'}")
    return pd.read_csv(path, index_col=0)


def load_consensus_boundary_papers(run_dir: Path) -> pd.DataFrame:
    """Boundary-papers ranking from consensus/boundary_papers.csv."""
    path = run_dir / "consensus" / "boundary_papers.csv"
    if not path.exists():
        raise FileNotFoundError(f"boundary_papers.csv not in {run_dir / 'consensus'}")
    return pd.read_csv(path)


def load_consensus_co_association(
    run_dir: Path, variant: str = "hard"
) -> np.ndarray | None:
    """N×N co-association matrix (hard or soft); None if not persisted."""
    path = run_dir / "consensus" / variant / "co_association.npy"
    if not path.exists():
        return None
    return np.load(path)


def load_consensus_dendrogram(
    run_dir: Path, variant: str = "hard"
) -> dict | None:
    """Linkage matrix + paper uids for dendrogram rendering."""
    path = run_dir / "consensus" / variant / "dendrogram.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_drift_summary(run_dir: Path) -> dict:
    """Drift headline numbers from drift/drift_summary.json."""
    path = run_dir / "drift" / "drift_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"drift_summary.json not in {run_dir / 'drift'}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_drift_centroid_cosine(run_dir: Path) -> pd.DataFrame | None:
    """Bin × bin centroid cosine matrix (Approach A); None if not on disk."""
    path = run_dir / "drift" / "approach_a" / "centroid_cosine.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)


def load_drift_neighbors(run_dir: Path) -> pd.DataFrame | None:
    """Per-bin Word2Vec neighbors (Approach B); None if not on disk."""
    path = run_dir / "drift" / "approach_b" / "per_bin_neighbors.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_drift_jaccard(run_dir: Path) -> pd.DataFrame | None:
    """Bin × bin neighborhood Jaccard (Approach B); None if not on disk."""
    path = run_dir / "drift" / "approach_b" / "neighborhood_jaccard.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)


def load_drift_llm_summaries(run_dir: Path) -> str | None:
    """LLM per-decade framing summaries as a single Markdown string."""
    path = run_dir / "drift" / "approach_c" / "per_bin_summaries.md"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")
