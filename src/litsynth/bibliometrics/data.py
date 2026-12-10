"""The corpus as the analysis reads it, and each paper's references as canonical keys.

The input is the dataset's ``Paper`` records (``litsynth.ingestion``), numbered with
the shared ``paper_id`` (``litsynth.ingestion.paper_ids.numbered_papers``).
``papers_to_frame`` turns them into one table with fixed column names; every later
step reads those names, so nothing in this package depends on the column headers of
the source format.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import pandas as pd

from litsynth.bibliometrics.config import BibliometricsConfig
from litsynth.bibliometrics.references import build_canonical_key_map, parse_cited_references

if TYPE_CHECKING:
    from litsynth.ingestion.base import Paper

log = logging.getLogger(__name__)

# Metadata columns of the corpus frame, in the order the node tables list them. Beside
# them the frame has ``paper_id`` and ``references`` (one string per cited reference).
METADATA_COLUMNS = ("eid", "title", "authors", "doi", "year", "journal", "citations", "abstract")

# litsynth.bibliometrics.references parses the Scopus reference format only.
SUPPORTED_SOURCES = frozenset({"scopus"})


def _missing_as_nan(value: Any) -> Any:  # Any: a field value of any type
    """None → NaN, the missing value pandas reads from an empty CSV cell."""
    return math.nan if value is None else value


def papers_to_frame(numbered: Iterable[tuple[int, Paper]],
                    cfg: BibliometricsConfig) -> pd.DataFrame:
    """One row per paper: ``paper_id``, the metadata columns and the references.

    ``authors`` is the author list joined with "; ", the form of the Scopus Authors
    cell that the labels and the citation matching parse. ``journal`` and ``eid`` are
    read from ``Paper.raw`` under the column names in ``cfg.raw_columns`` and left out
    when no column is configured; a configured column missing from the source row
    raises. Missing values are NaN, as in a frame read from the corpus CSV.
    """
    raw_columns = {"eid": cfg.raw_columns.record_id, "journal": cfg.raw_columns.journal}
    rows = []
    for paper_id, paper in numbered:
        if paper.source_db not in SUPPORTED_SOURCES:
            raise ValueError(
                f"paper {paper_id} ({paper.uid}) comes from {paper.source_db!r}; the "
                f"reference parser reads {sorted(SUPPORTED_SOURCES)} references only."
            )
        from_raw = {}
        for field, column in raw_columns.items():
            if column is None:
                continue
            if column not in paper.raw:
                raise ValueError(
                    f"raw_columns.{'record_id' if field == 'eid' else field} = {column!r} "
                    f"is not a column of the source row of paper {paper_id} ({paper.uid})."
                )
            from_raw[field] = paper.raw[column]
        values = {
            "title": paper.title,
            "authors": "; ".join(paper.authors) if paper.authors else None,
            "doi": paper.doi,
            "year": paper.year,
            "citations": paper.citation_count,
            "abstract": paper.abstract,
            **from_raw,
        }
        row: dict[str, Any] = {"paper_id": paper_id}  # Any: ids, strings, numbers, NaN
        row.update({col: _missing_as_nan(values[col]) for col in METADATA_COLUMNS
                    if col in values})
        row["references"] = list(paper.references)
        rows.append(row)
    return pd.DataFrame(rows)


def deduplicate_records(df: pd.DataFrame) -> pd.DataFrame:
    """Check ``paper_id`` and collapse rows that repeat a record id (the first is kept).

    paper_id is unique per row, not per paper: an export can list a record twice.
    """
    if df["paper_id"].isna().any() or df["paper_id"].duplicated().any():
        raise ValueError("Column 'paper_id' must be unique and non-empty for every paper.")
    df = df.copy()
    df["paper_id"] = df["paper_id"].astype("string").str.strip()

    if "eid" in df.columns:
        eid = df["eid"].astype("string").str.strip()
        dup = eid.notna() & (eid != "") & eid.duplicated(keep="first")
        if dup.any():
            log.info("Collapsed %d duplicate record(s) sharing a record id (kept the first "
                     "paper_id of each).", int(dup.sum()))
            df = df[~dup].reset_index(drop=True)
    return df


def prepare_reference_data(df: pd.DataFrame,
                           cfg: BibliometricsConfig) -> tuple[pd.DataFrame, pd.DataFrame, Counter]:
    """Canonical reference keys per paper and the exploded (paper_id, ref_key) table.

    Returns the papers with at least one usable reference (with ``ref_keys``, the keys
    after the fuzzy merge, and ``ref_keys_raw``, before it), the exploded table, and
    parsing statistics.
    """
    stats: Counter = Counter()
    cols_to_keep = ["paper_id", "references"] + [c for c in METADATA_COLUMNS if c in df.columns]

    working_df = df[cols_to_keep].copy()

    key_sets = [parse_cited_references(refs, stats, cfg) for refs in working_df["references"]]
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
