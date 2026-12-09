"""Curate the Wilden (2018) replication corpus (Scopus secondary-document export).

Input : data/raw/wilden/scopus_secondary_article/*.csv — the "cited by" list of the
        secondary document March (1991), Document type Article, 1991–2016 (4,840 records).
Steps : the two cleaning steps of the flow-corpus curation, with the same rules and the
        same code (litsynth.curation; parameters in config/curation/wilden.yaml); no
        citation and no journal criterion, because the reference study applied none.
  1. Placeholder abstracts — a record has no abstract if the field is a Scopus sentinel
     ("[No abstract available]") or shorter than 60 characters. Dropped and logged.
  2. Duplicate records — candidates share a first-author surname and a publication year
     within ±1; same article if the normalised titles are equal after a leading "Reprint
     of" / trailing footnote digit are removed, or their similarity ratio is ≥ 0.9. The
     higher-cited record is kept; the dropped record is logged with its kind.
  3. Canonical order — litsynth.curation.ranking.rank_dataframe (Cited by DESC,
     reference count DESC, Year DESC, DOI ASC, Title ASC); row number == paper_id.
Outputs:
  data/corpora/wilden_scopus_curated.csv               (raw columns, ranked)
  data/curation/wilden/wilden_dropped.csv              (every removed record + reason)
  data/curation/wilden/wilden_curation_summary.json    (counts for the report)

Usage: python scripts/curation/curate_wilden.py [--config wilden]
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from litsynth.curation import load_curation_config
from litsynth.curation.abstracts import has_real_abstract
from litsynth.curation.duplicates import duplicate_kind, find_near_duplicates
from litsynth.curation.ranking import RANK_SPEC, rank_dataframe
from litsynth.paths import PROJECT_ROOT


def _rel(path: Path) -> str:
    """Path relative to the project root when inside it (for logs and the summary)."""
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def main(config: str = "wilden") -> int:
    """Run the two cleaning steps, rank, and write the three outputs."""
    cfg = load_curation_config(config)
    source = cfg.input_file()
    out_csv = cfg.output
    drop_log_csv = cfg.work_dir / "wilden_dropped.csv"
    summary_json = cfg.work_dir / "wilden_curation_summary.json"

    df = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    n_in = len(df)

    # step 1 — placeholder abstracts
    df["has_abstract"] = df["Abstract"].apply(has_real_abstract, rules=cfg.abstracts)
    n_no_abstract = int((~df["has_abstract"]).sum())
    step1 = df[df["has_abstract"]].copy()

    # step 2 — duplicates (on the survivors of step 1, as in the flow corpus)
    dup_of = find_near_duplicates(step1, cfg.duplicates)
    step1["duplicate_of"] = pd.Series(dup_of, dtype="object").reindex(step1.index)
    kinds: dict[str, int] = {}
    kind_by_idx: dict[int, str] = {}
    kept_eid_by_idx: dict[int, str] = {}
    for idx, kept_idx in dup_of.items():
        kind = duplicate_kind(step1.loc[idx], step1.loc[kept_idx])
        kinds[kind] = kinds.get(kind, 0) + 1
        kind_by_idx[idx] = kind
        kept_eid_by_idx[idx] = step1.loc[kept_idx, "EID"]
    step2 = step1[step1["duplicate_of"].isna()].copy()

    # drop log
    cols = ["Title", "Source title", "Year", "Cited by", "DOI", "EID"]
    log_rows = []
    for _, r in df[~df["has_abstract"]].iterrows():
        log_rows.append({**r[cols].to_dict(),
                         "drop_reason": "no_abstract", "duplicate_kind": "", "duplicate_of_eid": ""})
    for idx, r in step1[step1["duplicate_of"].notna()].iterrows():
        log_rows.append({**r[cols].to_dict(),
                         "drop_reason": "duplicate", "duplicate_kind": kind_by_idx[idx],
                         "duplicate_of_eid": kept_eid_by_idx[idx]})
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log_rows).rename(columns={"Source title": "Source"}).to_csv(drop_log_csv, index=False)

    # step 3 — canonical order, raw columns only
    kept = step2.drop(columns=["has_abstract", "duplicate_of"])
    kept = rank_dataframe(kept).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out_csv, index=False)

    summary = {
        "curation_date": date.today().isoformat(),
        "input_csv": _rel(source),
        "output_csv": _rel(out_csv),
        "drop_log": _rel(drop_log_csv),
        "n_input_papers": n_in,
        "n_removed_no_abstract": n_no_abstract,
        "n_pass_abstract": int(len(step1)),
        "n_removed_duplicate": int(len(dup_of)),
        "duplicate_kinds": kinds,
        "n_kept": int(len(kept)),
        "filters_not_applied": ["citation_check", "journal_allowlist"],
        "abstract_rule": {"sentinels": sorted(cfg.abstracts.sentinels),
                          "min_abstract_chars": cfg.abstracts.min_chars},
        "duplicate_rule": {"year_tolerance": cfg.duplicates.year_tolerance,
                           "title_similarity": cfg.duplicates.title_similarity,
                           "keep_rule": "highest Cited by, then original order"},
        "sort": f"rank_dataframe: {RANK_SPEC}",
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_input_papers", "n_removed_no_abstract", "n_pass_abstract",
                                               "n_removed_duplicate", "duplicate_kinds", "n_kept")}, indent=2))
    print(f"wrote {_rel(out_csv)}, {_rel(drop_log_csv)}, {_rel(summary_json)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="wilden",
                    help="Study name under config/curation/ or a YAML path (default: wilden).")
    raise SystemExit(main(ap.parse_args().config))
