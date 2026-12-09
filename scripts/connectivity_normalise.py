"""Derive the per-year normalised connectivity table (the form of Wilden et al.'s Appendix A5).

The co-occurrence track writes ``cooccurrence/connectivity_table.parquet``: one row per year,
one column per community, values = the share of that year's papers that touch the community
(raw coverage, 0–100). The reference study's Appendix A5 reports connectivity differently:
within each year the most-connected theme is set to 100% and the others are expressed relative
to it, so every year column has one 100% entry and the table reads as a ranking of themes
within a year rather than as coverage. To compare our table with theirs on the same footing
this script derives that form — each row divided by its own maximum — and writes it next to
the raw table. The raw table is untouched and remains the primary artefact.

Years with fewer than ``--min-papers`` papers are flagged, because a 100% there rests on one
or two papers.

Outputs, under the run's cooccurrence/ directory:
  connectivity_table_normalised.csv   year, n_papers, one column per community (0–100)
  connectivity_table_normalised.md    the same, for reading

Usage: python scripts/connectivity_normalise.py --run-id 0db38048f9aa [--min-papers 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--min-papers", type=int, default=5,
                    help="years with fewer papers are flagged as low-confidence")
    args = ap.parse_args()
    run_dir = PROJECT_ROOT / "data" / "outputs" / args.run_id
    raw = pd.read_parquet(run_dir / "cooccurrence" / "connectivity_table.parquet")
    papers = pd.read_csv(run_dir / "papers_index.csv", low_memory=False)
    n_by_year = papers["year"].value_counts() if "year" in papers else pd.Series(dtype=int)

    communities = [c for c in raw.columns if c != "year"]
    values = raw[communities].astype(float)
    row_max = values.max(axis=1).replace(0, float("nan"))
    norm = (100 * values.div(row_max, axis=0)).round(1).fillna(0.0)
    out = pd.concat([raw[["year"]].astype(int), norm], axis=1)
    out.insert(1, "n_papers", out["year"].map(n_by_year).fillna(0).astype(int))
    out.insert(2, "low_confidence", out["n_papers"] < args.min_papers)
    out.to_csv(run_dir / "cooccurrence" / "connectivity_table_normalised.csv", index=False)

    lines = [f"# Connectivity per year, normalised to the year's most-connected community — run {args.run_id}", "",
             "Derived from `connectivity_table.parquet` (raw share of the year's papers touching each community) by "
             "dividing each year by its own maximum, which is how Appendix A5 of Wilden et al. (2018) reports "
             f"connectivity. Years with fewer than {args.min_papers} papers are marked low-confidence.", "",
             "| Year | Papers | " + " | ".join(communities) + " |", "|---|---|" + "---|" * len(communities)]
    for r in out.itertuples(index=False):
        flag = "*" if r.low_confidence else ""
        lines.append(f"| {r.year}{flag} | {r.n_papers} | " + " | ".join(f"{getattr(r, c):.0f}" for c in communities) + " |")
    lines += ["", "\\* fewer than the confidence floor of papers in that year."]
    (run_dir / "cooccurrence" / "connectivity_table_normalised.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"...\nwrote cooccurrence/connectivity_table_normalised.{{csv,md}} under {run_dir.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
