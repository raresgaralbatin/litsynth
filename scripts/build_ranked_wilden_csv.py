"""Write the Wilden (2018) replication corpus in canonical citation-rank order.

Input : the Scopus "cited by" export of March (1991) — Document type Article,
        1991–2016 — in data/raw/wilden_scopus_secondary_article/ (untouched).
Output: data/curation/wilden_scopus_ranked.csv — the same 4,840 records and
        columns, ordered by scripts/build_ranked_csik_csv.py::rank_dataframe
        (Cited by DESC, reference count DESC, Year DESC, DOI ASC, Title ASC),
        plus a leading ``paper_id`` column equal to the row number. Rows 1–500
        are therefore the 500 most-cited articles that Wilden used for coupling.

No record is removed: Wilden et al. applied no cleaning before coupling. The
text-mining pipeline drops placeholder abstracts and duplicates on its own.

Usage: python scripts/build_ranked_wilden_csv.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ranked_csik_csv import rank_dataframe  # noqa: E402

SOURCE_GLOB = PROJECT_ROOT / "data" / "raw" / "wilden_scopus_secondary_article" / "*.csv"
OUT = PROJECT_ROOT / "data" / "curation" / "wilden_scopus_ranked.csv"


def main() -> int:
    """Rank the export and write it with a paper_id column."""
    files = sorted(glob.glob(str(SOURCE_GLOB)))
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one Scopus CSV in {SOURCE_GLOB.parent}, found {len(files)}")
    raw = pd.read_csv(files[0], encoding="utf-8-sig", low_memory=False)
    ranked = rank_dataframe(raw).reset_index(drop=True)
    ranked.insert(0, "paper_id", range(1, len(ranked) + 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(OUT, index=False)
    print(f"source: {Path(files[0]).name} ({len(raw):,} rows)")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)} ({len(ranked):,} rows, {ranked.shape[1]} columns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
