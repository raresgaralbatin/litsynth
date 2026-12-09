"""Curate the Wilden (2018) replication corpus (Scopus secondary-document export).

Input : data/raw/wilden_scopus_secondary_article/*.csv — the "cited by" list of the
        secondary document March (1991), Document type Article, 1991–2016 (4,840 records).
Steps : the two cleaning steps of the flow-corpus curation, with the same rules and the
        same code (scripts/curate_csikszentmihalyi.py); no citation and no journal
        criterion, because the reference study applied none.
  1. Placeholder abstracts — a record has no abstract if the field is a Scopus sentinel
     ("[No abstract available]") or shorter than 60 characters. Dropped and logged.
  2. Duplicate records — candidates share a first-author surname and a publication year
     within ±1; same article if the normalised titles are equal after a leading "Reprint
     of" / trailing footnote digit are removed, or their similarity ratio is ≥ 0.9. The
     higher-cited record is kept; the dropped record is logged with its kind.
  3. Canonical order — scripts/build_ranked_csik_csv.py::rank_dataframe (Cited by DESC,
     reference count DESC, Year DESC, DOI ASC, Title ASC); row number == paper_id.
Outputs:
  data/raw/wilden_scopus_curated/wilden_scopus_curated.csv   (raw columns, ranked)
  data/curation/wilden_dropped.csv                            (every removed record + reason)
  data/curation/wilden_curation_summary.json                  (counts for the report)

Usage: python scripts/curate_wilden.py
"""

from __future__ import annotations

import glob
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ranked_csik_csv import rank_dataframe  # noqa: E402
from curate_csikszentmihalyi import (  # noqa: E402
    DUPLICATE_TITLE_SIMILARITY, DUPLICATE_YEAR_TOLERANCE, MIN_ABSTRACT_CHARS,
    find_near_duplicates, has_real_abstract,
)

SOURCE_GLOB = PROJECT_ROOT / "data" / "raw" / "wilden_scopus_secondary_article" / "*.csv"
OUT_CSV = PROJECT_ROOT / "data" / "raw" / "wilden_scopus_curated" / "wilden_scopus_curated.csv"
DROP_LOG = PROJECT_ROOT / "data" / "curation" / "wilden_dropped.csv"
SUMMARY = PROJECT_ROOT / "data" / "curation" / "wilden_curation_summary.json"


def duplicate_kind(dropped: pd.Series, kept: pd.Series) -> str:
    """Classify a duplicate pair for the report (same taxonomy as the flow corpus)."""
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


def main() -> int:
    """Run the two cleaning steps, rank, and write the three outputs."""
    files = sorted(glob.glob(str(SOURCE_GLOB)))
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one CSV in {SOURCE_GLOB.parent}, found {len(files)}")
    df = pd.read_csv(files[0], encoding="utf-8-sig", low_memory=False)
    n_in = len(df)

    # step 1 — placeholder abstracts
    df["has_abstract"] = df["Abstract"].apply(has_real_abstract)
    n_no_abstract = int((~df["has_abstract"]).sum())
    step1 = df[df["has_abstract"]].copy()

    # step 2 — duplicates (on the survivors of step 1, as in the flow corpus)
    dup_of = find_near_duplicates(step1)
    step1["duplicate_of"] = pd.Series(dup_of, dtype="object").reindex(step1.index)
    kinds = {}
    rows = []
    for idx, kept_idx in dup_of.items():
        kind = duplicate_kind(step1.loc[idx], step1.loc[kept_idx])
        kinds[kind] = kinds.get(kind, 0) + 1
        rows.append((idx, kind, step1.loc[kept_idx, "EID"]))
    kind_by_idx = {i: k for i, k, _ in rows}
    kept_eid_by_idx = {i: e for i, _, e in rows}
    step2 = step1[step1["duplicate_of"].isna()].copy()

    # drop log
    log_rows = []
    for idx, r in df[~df["has_abstract"]].iterrows():
        log_rows.append({**r[["Title", "Source title", "Year", "Cited by", "DOI", "EID"]].to_dict(),
                         "drop_reason": "no_abstract", "duplicate_kind": "", "duplicate_of_eid": ""})
    for idx, r in step1[step1["duplicate_of"].notna()].iterrows():
        log_rows.append({**r[["Title", "Source title", "Year", "Cited by", "DOI", "EID"]].to_dict(),
                         "drop_reason": "duplicate", "duplicate_kind": kind_by_idx[idx],
                         "duplicate_of_eid": kept_eid_by_idx[idx]})
    DROP_LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log_rows).rename(columns={"Source title": "Source"}).to_csv(DROP_LOG, index=False)

    # step 3 — canonical order, raw columns only
    kept = step2.drop(columns=["has_abstract", "duplicate_of"])
    kept = rank_dataframe(kept).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(OUT_CSV, index=False)

    summary = {
        "curation_date": date.today().isoformat(),
        "input_csv": str(Path(files[0]).relative_to(PROJECT_ROOT)),
        "output_csv": str(OUT_CSV.relative_to(PROJECT_ROOT)),
        "drop_log": str(DROP_LOG.relative_to(PROJECT_ROOT)),
        "n_input_papers": n_in,
        "n_removed_no_abstract": n_no_abstract,
        "n_pass_abstract": int(len(step1)),
        "n_removed_duplicate": int(len(dup_of)),
        "duplicate_kinds": kinds,
        "n_kept": int(len(kept)),
        "filters_not_applied": ["citation_check", "journal_allowlist"],
        "abstract_rule": {"sentinels": "as scripts/curate_csikszentmihalyi.py", "min_abstract_chars": MIN_ABSTRACT_CHARS},
        "duplicate_rule": {"year_tolerance": DUPLICATE_YEAR_TOLERANCE, "title_similarity": DUPLICATE_TITLE_SIMILARITY,
                           "keep_rule": "highest Cited by, then original order"},
        "sort": "rank_dataframe: Cited by DESC, References_count DESC, Year DESC, DOI ASC, Title ASC",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_input_papers", "n_removed_no_abstract", "n_pass_abstract",
                                               "n_removed_duplicate", "duplicate_kinds", "n_kept")}, indent=2))
    print(f"wrote {OUT_CSV.relative_to(PROJECT_ROOT)}, {DROP_LOG.relative_to(PROJECT_ROOT)}, {SUMMARY.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
