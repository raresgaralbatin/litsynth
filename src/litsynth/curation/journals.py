"""Journal-quality allowlist: the union of several journal rankings."""

from __future__ import annotations

import logging

import pandas as pd

from litsynth.curation.config import JournalLists
from litsynth.curation.text import normalize_title

log = logging.getLogger(__name__)


def build_allowlist(lists: JournalLists) -> pd.DataFrame:
    """FT50 ∪ ABS-Marketing ≥ 3 ∪ VHB-Marketing ≥ B ∪ Scopus-Q1-Marketing.

    Returns one row per normalised journal title with the rankings it appears
    in (``sources``, semicolon-joined) and their number (``n_sources``).
    The VHB and Scopus-Q1 lists are optional; a missing one is logged.
    """
    entries: dict[str, dict] = {}

    def add(title: str, source: str) -> None:
        norm = normalize_title(title)
        if not norm:
            return
        if norm not in entries:
            entries[norm] = {"title": title.strip(), "normalized_title": norm, "sources": set()}
        entries[norm]["sources"].add(source)

    ft = pd.read_excel(lists.ft50_xlsx, sheet_name="FT50 (2016)")
    for t in ft["Title"].dropna():
        add(str(t), "FT50")

    abs_df = pd.read_excel(lists.ft50_xlsx, sheet_name="ABS Marketing (2024)")
    abs_filtered = abs_df[abs_df["Ranking 2024"].astype(str).isin(["3", "4", "4*"])]
    for t in abs_filtered["Title"].dropna():
        add(str(t), "ABS≥3")

    if lists.vhb_csv.exists():
        vhb = pd.read_csv(lists.vhb_csv)
        for t in vhb[vhb["Rating"].isin(["A+", "A", "B"])]["Title"].dropna():
            add(str(t), "VHB≥B")
    else:
        log.warning("VHB list not found at %s; skipping", lists.vhb_csv)

    if lists.scopus_q1_csv.exists():
        q1 = pd.read_csv(lists.scopus_q1_csv)
        title_col = next(
            (c for c in q1.columns if c.lower() in ("title", "journal", "name", "source title")),
            None,
        )
        if title_col is None:
            log.warning("%s has no title-like column; skipping Q1", lists.scopus_q1_csv)
        else:
            for t in q1[title_col].dropna():
                add(str(t), "ScopusQ1")
    else:
        log.warning("Scopus Q1 list not found at %s; skipping", lists.scopus_q1_csv)

    rows = [{
        "title": e["title"],
        "normalized_title": e["normalized_title"],
        "sources": ";".join(sorted(e["sources"])),
        "n_sources": len(e["sources"]),
    } for e in entries.values()]
    return pd.DataFrame(rows).sort_values("title").reset_index(drop=True)
