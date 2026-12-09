"""Write the Wilden (2018) replication corpus in canonical citation-rank order.

Input : the Scopus "cited by" export of March (1991) — Document type Article,
        1991–2016 — in data/raw/wilden/scopus_secondary_article/ (untouched).
Output: data/curation/wilden/wilden_scopus_ranked.csv — the same 4,840 records and
        columns, ordered by litsynth.curation.ranking.rank_dataframe
        (Cited by DESC, reference count DESC, Year DESC, DOI ASC, Title ASC),
        plus a leading ``paper_id`` column equal to the row number. Rows 1–500
        are therefore the 500 most-cited articles that Wilden used for coupling.

No record is removed: Wilden et al. applied no cleaning before coupling. The
text-mining pipeline drops placeholder abstracts and duplicates on its own.

Usage: python scripts/curation/build_ranked_wilden_csv.py
"""

from __future__ import annotations

import argparse

import pandas as pd

from litsynth.curation import load_curation_config
from litsynth.curation.ranking import rank_dataframe
from litsynth.ingestion.paper_ids import PAPER_ID_COLUMN


def main(config: str = "wilden") -> int:
    """Rank the export and write it with a paper_id column."""
    cfg = load_curation_config(config)
    source = cfg.input_file()
    out = cfg.work_dir / "wilden_scopus_ranked.csv"
    raw = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    ranked = rank_dataframe(raw).reset_index(drop=True)
    ranked.insert(0, PAPER_ID_COLUMN, range(1, len(ranked) + 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out, index=False)
    print(f"source: {source.name} ({len(raw):,} rows)")
    print(f"wrote {out} ({len(ranked):,} rows, {ranked.shape[1]} columns)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="wilden",
                    help="Study name under config/curation/ or a YAML path (default: wilden).")
    raise SystemExit(main(ap.parse_args().config))
