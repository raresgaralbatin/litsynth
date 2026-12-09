"""Near-duplicate records: the same article indexed twice.

Found in practice: a legacy JSTOR DOI (10.2307/…) beside the publisher's DOI,
DOIs differing only in case, a DOI-less re-index next to the DOI'd record, an
exact repeat, and a journal's "Reprint of …" republication.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import pandas as pd

from litsynth.curation.config import DuplicateRules
from litsynth.curation.text import first_author_surname, normalize_title


def duplicate_title_key(title: object) -> str:
    """Normalised title minus a leading "reprint of" and a trailing footnote digit.

    The two ways a re-indexed record's title was found to differ from the original's.
    """
    t = normalize_title(title)
    t = re.sub(r"^reprint of\s+", "", t)
    t = re.sub(r"\s\d$", "", t)
    return t


def find_near_duplicates(df: pd.DataFrame, rules: DuplicateRules) -> pd.Series:
    """Map index-of-dropped-row → index-of-kept-row for near-duplicate records.

    Within each first-author surname, rows are ordered by ``Cited by``
    descending (ties: original order) and compared pairwise. A lower-ranked
    row is a duplicate of a higher-ranked one when their years differ by at
    most ``rules.year_tolerance`` and their title keys are equal or their
    sequence-similarity ratio (difflib) is at least ``rules.title_similarity``.
    The highest-cited record of a group is kept; every other member points to it.
    """
    # helper columns get plain names: itertuples() renames underscore-prefixed ones
    work = df.assign(
        dup_key=df["Title"].apply(duplicate_title_key),
        dup_fa=df["Authors"].apply(first_author_surname),
        dup_cited=pd.to_numeric(df["Cited by"], errors="coerce").fillna(0),
        dup_year=pd.to_numeric(df["Year"], errors="coerce"),
        dup_ord=range(len(df)),
    ).sort_values(["dup_cited", "dup_ord"], ascending=[False, True])
    dup_of: dict[int, int] = {}
    for _, grp in work.groupby("dup_fa", sort=False):
        if len(grp) < 2:
            continue
        rows = list(grp.itertuples())
        for a in range(len(rows)):
            if rows[a].Index in dup_of:
                continue
            for b in range(a + 1, len(rows)):
                if rows[b].Index in dup_of:
                    continue
                ra, rb = rows[a], rows[b]
                if pd.isna(ra.dup_year) or pd.isna(rb.dup_year) \
                        or abs(ra.dup_year - rb.dup_year) > rules.year_tolerance:
                    continue
                same = ra.dup_key == rb.dup_key or SequenceMatcher(
                    None, ra.dup_key, rb.dup_key).ratio() >= rules.title_similarity
                if same:
                    dup_of[rb.Index] = ra.Index
    return pd.Series(dup_of, dtype="object")


def duplicate_kind(dropped: pd.Series, kept: pd.Series) -> str:
    """Classify a duplicate pair for the drop log and the report."""
    d_doi = dropped["DOI"].strip() if isinstance(dropped["DOI"], str) else ""
    k_doi = kept["DOI"].strip() if isinstance(kept["DOI"], str) else ""
    if str(dropped["Title"]).lower().startswith("reprint of"):
        return "journal_reprint"
    if d_doi and k_doi and d_doi.lower() == k_doi.lower():
        return "identical_doi" if d_doi == k_doi else "doi_case_variant"
    if not d_doi or not k_doi:
        return "doi_less_reindex"
    if d_doi.startswith("10.2307") != k_doi.startswith("10.2307"):
        return "legacy_jstor_vs_publisher_doi"
    return "two_publisher_dois"
