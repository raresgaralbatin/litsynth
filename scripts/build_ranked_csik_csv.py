"""Produce a citation-ranked copy of the curated csik corpus.

Reads ``data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv``
and writes a sibling ``..._ranked.csv`` (same columns, same row count, just
reordered). The original file is NOT touched — the ranked copy is what gets
handed to the bibliometric teammate so both sides reference the same row
order; the canonical pipeline source stays at the original path until you
decide to swap (see docs/CSIK_CANONICAL_REORDER_PLAN.md for that step).

Sort spec (descending priority):
  1. ``Cited by`` DESC                  — primary ranking signal
  2. ``References_count`` DESC          — count of semicolon-separated entries
                                          in the ``References`` column;
                                          missing => 0 (sorted to the bottom)
  3. ``Year`` DESC                      — teammate's tie-break: newer first
  4. ``DOI`` ASC                        — stable cross-tool tie-break
  5. ``Title`` ASC                      — final fallback for DOI-less rows

The sort is stable (``kind="mergesort"``) so the same input always yields
the same row order across machines and pandas versions.

Scope is csik-only. The ``References_count`` step depends on Scopus's
semicolon-delimited reference field, which other source formats (WoS .txt
export, OpenAlex, etc.) don't share; making it cross-source would require
per-source enrichment logic that we don't need today.

Usage:
    python scripts/build_ranked_csik_csv.py
    python scripts/build_ranked_csik_csv.py --in PATH --out PATH

After sanity-checking the output:
    head -2 data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_ranked.csv

it can be shared with the teammate verbatim. He uses ``df.head(500)`` for
his top-500-most-cited subset.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = (PROJECT_ROOT / "data" / "raw" /
              "csikszentmihalyi_source_enhanced" / "csikszentmihalyi_curated.csv")
DEFAULT_OUT = DEFAULT_IN.with_name("csikszentmihalyi_curated_ranked.csv")

log = logging.getLogger("rank_csik")


def _count_references(value: object) -> int:
    """Count semicolon-separated reference entries.

    Scopus stores cited references as a single string with entries joined by
    ``"; "``. We split on the bare semicolon (any surrounding whitespace gets
    stripped after split) and discard empty fragments so that trailing
    separators and double-semicolons don't inflate the count.
    """
    if not isinstance(value, str) or not value.strip():
        return 0
    return sum(1 for part in value.split(";") if part.strip())


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--in", dest="in_path", type=Path, default=DEFAULT_IN,
                        help=f"Source CSV (default: {DEFAULT_IN.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--out", dest="out_path", type=Path, default=DEFAULT_OUT,
                        help=f"Output CSV (default: {DEFAULT_OUT.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--quiet", action="store_true",
                        help="Reduce log verbosity (warnings + errors only).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.in_path.exists():
        parser.error(f"Source CSV not found: {args.in_path}")

    log.info("Reading %s", args.in_path)
    df = pd.read_csv(args.in_path)
    n_rows = len(df)
    log.info("Loaded %d rows", n_rows)

    # ------------------------------------------------------------------
    # Schema check — fail loud if the expected columns are missing.
    # ------------------------------------------------------------------
    required = ["Cited by", "References", "Year", "DOI", "Title"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        parser.error(
            f"Source CSV is missing expected Scopus columns: {missing}. "
            f"Available columns: {list(df.columns)[:15]}..."
        )

    # ------------------------------------------------------------------
    # Derive the secondary sort key without persisting it.
    # ------------------------------------------------------------------
    references_count = df["References"].map(_count_references)
    log.info(
        "References_count: mean=%.1f, max=%d, n_zero=%d / %d (%.0f%%)",
        references_count.mean(),
        references_count.max(),
        (references_count == 0).sum(),
        n_rows,
        100 * (references_count == 0).mean(),
    )

    # ------------------------------------------------------------------
    # Coerce Cited by / Year to numeric defensively. Scopus exports
    # occasionally have blanks; treat them as 0 / NaN respectively so the
    # sort is well-defined.
    # ------------------------------------------------------------------
    cited_by = pd.to_numeric(df["Cited by"], errors="coerce").fillna(0).astype(int)
    year = pd.to_numeric(df["Year"], errors="coerce")

    # We attach the helper columns to a working copy ONLY for sorting; they
    # are dropped before write so the output schema matches the input.
    df_sort = df.assign(
        _cited_by_int=cited_by,
        _refs_count=references_count,
        _year_num=year,
    )

    log.info(
        "Sorting by Cited by DESC, References_count DESC, Year DESC, "
        "DOI ASC, Title ASC (stable mergesort)"
    )
    df_sorted = df_sort.sort_values(
        by=["_cited_by_int", "_refs_count", "_year_num", "DOI", "Title"],
        ascending=[False, False, False, True, True],
        na_position="last",
        kind="mergesort",
    ).drop(columns=["_cited_by_int", "_refs_count", "_year_num"]).reset_index(drop=True)

    assert len(df_sorted) == n_rows, "row count drifted during sort"

    # ------------------------------------------------------------------
    # Write the output. We deliberately use ``index=False`` and the default
    # ``"\r\n"`` line terminator (pandas default on Windows-friendly CSV).
    # ------------------------------------------------------------------
    log.info("Writing %s", args.out_path)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    df_sorted.to_csv(args.out_path, index=False)

    log.info("Done. Top 3 by sort key:")
    preview = df_sorted.head(3)[["Title", "Cited by", "Year", "DOI"]]
    for _, row in preview.iterrows():
        title = (row["Title"][:70] + "…") if isinstance(row["Title"], str) and len(row["Title"]) > 70 else row["Title"]
        log.info(
            "  Cited=%5s  Year=%s  %s  (%s)",
            row["Cited by"], row["Year"], title, row["DOI"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
