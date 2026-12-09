"""Load the curated corpus and explode each paper's reference list into canonical keys."""

from __future__ import annotations

import logging
from collections import Counter

import pandas as pd

from litsynth.bibliometrics.config import BibliometricsConfig
from litsynth.bibliometrics.references import build_canonical_key_map, parse_cited_references

log = logging.getLogger(__name__)


def load_scopus_data(df: pd.DataFrame, cfg: BibliometricsConfig) -> pd.DataFrame:
    """Validate the corpus frame and key every row by the shared paper id.

    ``df`` is the curated corpus with its ``paper_id`` column
    (``litsynth.ingestion.paper_ids.number_papers``).
    """
    for col in (cfg.cited_ref_col, cfg.id_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' is missing in the data frame.")

    # Stable paper identity: the dataset's own paper_id is the SINGLE id used everywhere
    if df[cfg.id_col].isna().any() or df[cfg.id_col].duplicated().any():
        raise ValueError(f"Column '{cfg.id_col}' must be unique and non-empty for every paper.")
    df["paper_id"] = df[cfg.id_col].astype("string").str.strip()

    # paper_id is unique per ROW, not per paper, so exact EID duplicates are collapsed here.
    if cfg.eid_col in df.columns:
        eid = df[cfg.eid_col].astype("string").str.strip()
        dup = eid.notna() & (eid != "") & eid.duplicated(keep="first")
        if dup.any():
            log.info(f"Note: collapsed {int(dup.sum())} duplicate record(s) sharing an existing "
                  f"{cfg.eid_col} (kept the first {cfg.id_col} of each).")
            df = df[~dup].reset_index(drop=True)
    return df


def prepare_reference_data(df: pd.DataFrame, cfg: BibliometricsConfig) -> tuple[pd.DataFrame, pd.DataFrame, Counter]:
    stats = Counter()
    optional_cols = [cfg.title_col, cfg.doi_col, cfg.citations_col, cfg.author_col,
                     cfg.year_col, cfg.source_col, cfg.eid_col, cfg.abstract_col]
    cols_to_keep = ["paper_id", cfg.cited_ref_col] + [c for c in optional_cols if c in df.columns]

    working_df = df[cols_to_keep].copy()

    key_sets = [parse_cited_references(cell, stats, cfg) for cell in working_df[cfg.cited_ref_col]]
    raw_key_sets = [set(ks) for ks in key_sets]

    if cfg.enable_dedup:
        all_keys = {k for ks in key_sets for k in ks}
        canonical = build_canonical_key_map(all_keys, cfg.dedup_threshold)
        key_sets = [{canonical[k] for k in ks} for ks in key_sets]
        stats["keys_before_dedup"] = len(all_keys)
        stats["keys_after_dedup"] = len(set(canonical.values()))

    working_df["ref_keys"] = [sorted(ks) for ks in key_sets]
    working_df["ref_keys_raw"] = [sorted(ks) for ks in raw_key_sets]
    working_df["n_ref_keys"] = [len(ks) for ks in key_sets]

    initial_count = len(working_df)
    working_df = working_df[working_df["n_ref_keys"] > 0].copy()
    stats["papers_without_refs"] = initial_count - len(working_df)
    stats["papers_with_refs"] = len(working_df)

    exploded_refs = (
        working_df[["paper_id", "ref_keys"]]
        .explode("ref_keys")
        .rename(columns={"ref_keys": "ref_key"})
        .dropna(subset=["ref_key"])
        .assign(paper_id=lambda d: d["paper_id"].astype(str))
        .drop_duplicates(subset=["paper_id", "ref_key"])
        .reset_index(drop=True)
    )

    return working_df, exploded_refs, stats
