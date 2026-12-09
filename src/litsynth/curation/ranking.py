"""The canonical citation-rank order of a curated corpus.

THE single definition of the row order that both halves of the project treat
as ``paper_id`` (row number; see ``litsynth.ingestion.paper_ids``).
"""

from __future__ import annotations

import pandas as pd

RANK_REQUIRED_COLUMNS = ["Cited by", "References", "Year", "DOI", "Title"]
RANK_SPEC = "Cited by DESC, References_count DESC, Year DESC, DOI ASC, Title ASC"


def count_references(value: object) -> int:
    """Number of semicolon-separated entries in a Scopus ``References`` cell (0 if empty)."""
    if not isinstance(value, str) or not value.strip():
        return 0
    return sum(1 for part in value.split(";") if part.strip())


def rank_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` in canonical citation-rank order.

    Sort keys (stable mergesort, so the order is identical across machines
    and pandas versions):

      1. ``Cited by`` DESC
      2. ``References_count`` DESC  (``count_references`` of ``References``)
      3. ``Year`` DESC
      4. ``DOI`` ASC
      5. ``Title`` ASC

    Helper columns live on a working copy only, so the output schema matches
    the input. The reference count makes this Scopus-specific: other exports
    (WoS, OpenAlex) store references differently.
    """
    missing = [c for c in RANK_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Source CSV is missing expected Scopus columns: {missing}. "
            f"Available columns: {list(df.columns)[:15]}..."
        )
    df_sort = df.assign(
        _cited_by_int=pd.to_numeric(df["Cited by"], errors="coerce").fillna(0).astype(int),
        _refs_count=df["References"].map(count_references),
        _year_num=pd.to_numeric(df["Year"], errors="coerce"),
    )
    df_sorted = df_sort.sort_values(
        by=["_cited_by_int", "_refs_count", "_year_num", "DOI", "Title"],
        ascending=[False, False, False, True, True],
        na_position="last",
        kind="mergesort",
    ).drop(columns=["_cited_by_int", "_refs_count", "_year_num"]).reset_index(drop=True)
    assert len(df_sorted) == len(df), "row count drifted during sort"
    return df_sorted
