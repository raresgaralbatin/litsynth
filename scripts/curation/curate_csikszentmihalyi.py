"""Curate the Csikszentmihalyi Scopus dataset — version 4 (2026-09-08).

Produces the analysis corpus from the supervisor's raw Scopus export. Four
filters are applied, with one recovery step in between, then the survivors are
written in canonical citation-rank order so that the row number IS the shared
``paper_id`` both project halves quote. Parameters: config/curation/flow.yaml;
the steps themselves: src/litsynth/curation/.

v3 adds the abstract-recovery step (3a) at the supervisor's request: instead
of dropping every record whose abstract Scopus failed to export, the missing
abstracts were looked up by hand at the publisher / Crossref / OpenAlex and
put back where one exists. The look-up is recorded row by row in
``data/curation/flow/no_abstract_recovery.csv`` (status, source, note, text); this
script only reads that file. Nothing about the recovery is hard-coded here.

v4 corrects two faults found when the whole curation was audited (2026-09-08):
the citation check (filter 1) was stricter than Scopus's own reference search
and had excluded 358 records that do cite Csikszentmihalyi under a misspelled
or mis-parsed name, 83 of them in allowlisted journals; and the near-duplicate
key (filter 4) missed two pairs whose titles differ by a footnote digit or a
"Reprint of" prefix. Both rules are now stated in full below. The FT50 list
is used exactly as the supervisor supplied it.

Filters 1–2 are the supervisor's instructions (unchanged from v1):

1.  **Citation check** — the paper must cite at least one work by Mihaly
    Csikszentmihalyi (litsynth.curation.citations): a fuzzy surname match in
    the author field (the export contains more than 50 spellings:
    czikszentmihalyi ×76, csikzentmihalyi ×68, csikszentimihalyi ×22, …; the
    v1–v3 regex ``csikszentmih[aá]l?yi?`` matched none of these and wrongly
    removed 358 records), the swapped name "Mihaly C." (15 records), or an
    author-less reference starting with one of the titles in
    ``config/curation/flow_work_titles.txt`` (11 records).

2.  **Journal quality** — ``Source title`` must normalise to a member of the
    union of FT50 ∪ ABS-Marketing ≥ 3 ∪ VHB-Marketing ≥ B ∪ Scopus-Q1-Marketing
    (litsynth.curation.journals).

Filters 3–4 were added in v2 after two faults were found while writing the
report (Sections 4.3.3–4.3.4):

3a. **Abstract recovery** (v3) — for every survivor of 1+2 whose abstract is
    a placeholder, look the record up (by Scopus EID) in
    ``no_abstract_recovery.csv``. Rows whose ``status`` starts with
    ``RECOVERED`` have their ``Abstract`` replaced by the recovered text and
    the source is written to a new ``Abstract source`` column. Rows with any
    other status (no abstract exists; too short to model) fall through to
    filter 3 and are dropped with the recovery status appended to the reason.

3.  **Abstract present** — Scopus writes the literal string
    ``[No abstract available]`` where an abstract is missing. That string is
    non-empty, so the pipeline's "has an abstract" test let 26 such records
    through; 5 of BERTopic's 10 outliers were these. Rows whose abstract is a
    known placeholder, or shorter than ``abstracts.min_chars``, are dropped.
    (The 132 placeholder rows are the ONLY abstracts under 60 characters in
    the raw export — verified 2026-09-03.)

4.  **Near-duplicate records** — the same article indexed twice
    (litsynth.curation.duplicates): same first-author surname, years within
    ``duplicates.year_tolerance``, titles equal after dropping a leading
    "reprint of" and a trailing footnote digit, or at least
    ``duplicates.title_similarity`` similar. The record with the HIGHER
    ``Cited by`` is kept; the other is logged with a pointer to the kept row.
    14 pairs on the v4 corpus.

Every excluded record — from all four filters — is written to ONE drop log
with its reason(s).

Outputs (all suffixed with the config's ``version``; earlier versions are never
overwritten):
  - data/corpora/csikszentmihalyi_curated_v4.csv
        Raw-export columns plus three provenance columns — ``Abstract source``
        ("scopus" or the recovery source), ``Citation match rule`` (a/b/c) and
        ``Citation match reference`` (the reference that satisfied filter 1) —
        in canonical citation-rank order (litsynth.curation.ranking).
        Row N == paper_id N.
  - data/curation/flow/dropped_papers_v4.csv         every removed record + reason
  - data/curation/flow/journal_allowlist.csv          the unified allowlist
  - data/curation/flow/curation_summary_v4.json       counts for every stage

Usage:
    python scripts/curation/curate_csikszentmihalyi.py --dry-run   # print, write nothing
    python scripts/curation/curate_csikszentmihalyi.py             # write the v4 files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from litsynth.curation import load_curation_config
from litsynth.curation.abstracts import has_real_abstract, load_abstract_recovery
from litsynth.curation.citations import citation_match, load_work_titles
from litsynth.curation.duplicates import duplicate_kind, find_near_duplicates
from litsynth.curation.journals import build_allowlist
from litsynth.curation.ranking import RANK_SPEC, rank_dataframe
from litsynth.curation.text import normalize_source_title
from litsynth.paths import PROJECT_ROOT


def _rel(path: Path) -> str:
    """Path relative to the project root when inside it (for logs and the summary)."""
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def main(config: str = "flow", dry_run: bool = False) -> None:
    """Apply filters 1-4, rank the survivors and write corpus, drop log and summary."""
    cfg = load_curation_config(config)
    if cfg.citation is None or cfg.journals is None or cfg.abstracts.recovery_table is None:
        raise ValueError("the flow curation needs citation, journals and a recovery_table")
    version = cfg.version
    scopus_csv = cfg.input_file()
    out_csv = cfg.output
    dropped_csv = cfg.work_dir / f"dropped_papers_{version}.csv"
    allowlist_csv = cfg.work_dir / "journal_allowlist.csv"
    summary_json = cfg.work_dir / f"curation_summary_{version}.json"
    abstract_ok = lambda a: has_real_abstract(a, cfg.abstracts)  # noqa: E731

    assert out_csv not in cfg.frozen_outputs, "refusing to overwrite an earlier curated corpus"

    print(f"Curation {version}{'  [DRY RUN — nothing will be written]' if dry_run else ''}")
    print("\nBuilding journal allowlist …")
    allowlist = build_allowlist(cfg.journals)
    print(f"  {len(allowlist)} unique journals across all rankings")

    print(f"\nLoading Scopus corpus from {_rel(scopus_csv)} …")
    df = pd.read_csv(scopus_csv, encoding="utf-8-sig", low_memory=False)
    n_input = len(df)
    print(f"  {n_input} papers loaded")

    # ---- Filter 1: citation check ------------------------------------------
    work_titles = load_work_titles(cfg.citation.work_titles)
    matches = df["References"].apply(lambda r: citation_match(r, work_titles, cfg.citation))
    df["citation_rule"] = [m[0] for m in matches]
    df["citation_evidence"] = [m[1] for m in matches]
    df["cites_csik"] = df["citation_rule"] != ""
    n_cites = int(df["cites_csik"].sum())
    rule_counts = {k: int(v) for k, v in df["citation_rule"].replace("", "none").value_counts().items()}
    print(f"\nFilter 1 — cites Csikszentmihalyi:          {n_cites:5d} / {n_input} pass  {rule_counts}")

    # ---- Filter 2: journal allowlist ---------------------------------------
    allow_set = set(allowlist["normalized_title"])
    df["source_norm"] = df["Source title"].apply(normalize_source_title)
    df["in_allowlist"] = df["source_norm"].isin(allow_set)
    n_journal = int(df["in_allowlist"].sum())
    print(f"Filter 2 — journal in allowlist:             {n_journal:5d} / {n_input} pass")

    df["pass_1_2"] = df["cites_csik"] & df["in_allowlist"]
    n_pass_12 = int(df["pass_1_2"].sum())
    print(f"Filters 1+2 (supervisor's criteria):         {n_pass_12:5d} kept")

    # ---- Step 3a: abstract recovery (v3) ----------------------------------
    # Survivors of 1+2 whose abstract is a placeholder are looked up by EID
    # in the hand-verified recovery table. Where a real abstract was found it
    # replaces the placeholder and the source is recorded; everything else
    # falls through to filter 3 unchanged.
    recovery = load_abstract_recovery(cfg.abstracts)
    prefix = cfg.abstracts.recovered_status_prefix
    df["Abstract source"] = "scopus"
    df["recovery_status"] = ""
    placeholder = df["pass_1_2"] & ~df["Abstract"].apply(abstract_ok)
    n_placeholder = int(placeholder.sum())
    n_recovered = 0
    for idx in df.index[placeholder]:
        eid = df.at[idx, "EID"]
        if eid not in recovery.index:
            continue  # not looked up → stays a placeholder → dropped by filter 3
        row = recovery.loc[eid]
        df.at[idx, "recovery_status"] = row["status"]
        if row["status"].startswith(prefix):
            df.at[idx, "Abstract"] = row["abstract"]
            df.at[idx, "Abstract source"] = row["abstract_source"]
            n_recovered += 1
    n_not_looked_up = int((placeholder & (df["recovery_status"] == "")).sum())
    print(f"Step 3a — abstract recovery:                 {n_recovered:5d} of {n_placeholder} "
          f"placeholder abstracts recovered ({n_not_looked_up} not in recovery table)")

    # ---- Filter 3: abstract present (on the survivors of 1+2, after 3a) ----
    df["has_abstract"] = df["Abstract"].apply(abstract_ok)
    df["pass_3"] = df["pass_1_2"] & df["has_abstract"]
    n_no_abstract = int((df["pass_1_2"] & ~df["has_abstract"]).sum())
    n_pass_3 = int(df["pass_3"].sum())
    print(f"Filter 3 — abstract present:                 {n_pass_3:5d} kept  "
          f"({n_no_abstract} placeholder/short abstracts removed)")

    # ---- Filter 4: near-duplicates (on the survivors of 1-3) ---------------
    survivors = df[df["pass_3"]]
    dup_of = find_near_duplicates(survivors, cfg.duplicates)
    df["duplicate_of"] = pd.NA
    df.loc[dup_of.index, "duplicate_of"] = dup_of
    df["pass_4"] = df["pass_3"] & df["duplicate_of"].isna()
    n_dups = int((df["pass_3"] & df["duplicate_of"].notna()).sum())
    n_keep = int(df["pass_4"].sum())
    print(f"Filter 4 — near-duplicate records:           {n_keep:5d} kept  "
          f"({n_dups} duplicates removed)")

    # ---- Drop log (every excluded record, all four filters) ----------------
    def reasons(r: pd.Series) -> str:
        out: list[str] = []
        if not r["cites_csik"]:
            out.append("no_csik_citation")
        if not r["in_allowlist"]:
            out.append("journal_not_in_allowlist")
        if r["pass_1_2"] and not r["has_abstract"]:
            status = r["recovery_status"]
            out.append(f"no_abstract:{status}" if status else "no_abstract")
        if r["pass_3"] and pd.notna(r["duplicate_of"]):
            kept = df.loc[r["duplicate_of"]]
            kept_ref = kept["DOI"] if isinstance(kept["DOI"], str) and kept["DOI"].strip() else kept["EID"]
            out.append(f"duplicate_of:{kept_ref}")
        return ";".join(out)

    def kind(r: pd.Series) -> str:
        """Duplicate class for the report (empty for non-duplicates)."""
        return "" if pd.isna(r["duplicate_of"]) else duplicate_kind(r, df.loc[r["duplicate_of"]])

    dropped = df[~df["pass_4"]].copy()
    dropped["drop_reasons"] = dropped.apply(reasons, axis=1)
    dropped["duplicate_kind"] = dropped.apply(kind, axis=1)
    drop_log = dropped[[
        "Title", "Source title", "Year", "Cited by", "DOI", "EID", "drop_reasons",
        "citation_rule", "duplicate_kind",
    ]].rename(columns={"Source title": "Source"})

    # ---- Curated dataset, in canonical citation-rank order -----------------
    kept = df[df["pass_4"]].drop(columns=[
        "cites_csik", "source_norm", "in_allowlist", "pass_1_2",
        "has_abstract", "pass_3", "duplicate_of", "pass_4", "recovery_status",
    ]).rename(columns={
        # provenance columns that travel with the corpus (see module docstring)
        "citation_rule": "Citation match rule",
        "citation_evidence": "Citation match reference",
    })
    kept_ranked = rank_dataframe(kept)

    # ---- Report ------------------------------------------------------------
    print("\nRecovered by step 3a (abstract put back, with source):")
    for _, r in df[placeholder & df["has_abstract"]].iterrows():
        print(f"  {str(r['Year']):>4}  {str(r['Abstract source'])[:34]:34s}  {str(r['Title'])[:58]}")

    print("\nRemoved by filter 3 (no abstract, with recovery status):")
    for _, r in df[df["pass_1_2"] & ~df["has_abstract"]].iterrows():
        print(f"  {str(r['Year']):>4}  {str(r['recovery_status'])[:28]:28s}  {str(r['Title'])[:58]}")

    print("\nRemoved by filter 4 (near-duplicate → kept record):")
    for _, r in df[df["pass_3"] & df["duplicate_of"].notna()].iterrows():
        k = df.loc[r["duplicate_of"]]
        print(f"  DROP  {str(r['Year']):>4}  cited={int(r['Cited by']):5d}  {str(r['DOI'])[:32]:32s}  {str(r['Title'])[:48]}")
        print(f"  KEEP  {str(k['Year']):>4}  cited={int(k['Cited by']):5d}  {str(k['DOI'])[:32]:32s}")

    summary = {
        "curation_version": version,
        "input_csv": _rel(scopus_csv),
        "output_csv": _rel(out_csv),
        "drop_log": _rel(dropped_csv),
        "n_input_papers": n_input,
        "n_cites_csik": n_cites,
        "n_in_allowlist": n_journal,
        "n_pass_filters_1_2": n_pass_12,
        "n_placeholder_abstract_scopus": n_placeholder,
        "n_abstract_recovered": n_recovered,
        "n_placeholder_not_in_recovery_table": n_not_looked_up,
        "recovery_table": _rel(cfg.abstracts.recovery_table),
        "recovery_by_source": {
            k: int(v) for k, v in
            df.loc[placeholder & df["has_abstract"], "Abstract source"].value_counts().items()
        },
        "not_recovered_by_status": {
            k: int(v) for k, v in
            df.loc[df["pass_1_2"] & ~df["has_abstract"], "recovery_status"].value_counts().items()
        },
        "n_removed_no_abstract": n_no_abstract,
        "n_pass_filter_3": n_pass_3,
        "n_removed_near_duplicate": n_dups,
        "near_duplicate_kinds": {
            k: int(v) for k, v in dropped.loc[dropped["duplicate_kind"] != "", "duplicate_kind"]
            .value_counts().items()
        },
        "n_kept": n_keep,
        "n_dropped_total": int(len(dropped)),
        "drop_reasons_filters_1_2": {
            "no_csik_citation_only": int(((~df["cites_csik"]) & df["in_allowlist"]).sum()),
            "journal_only": int((df["cites_csik"] & (~df["in_allowlist"])).sum()),
            "both_reasons": int(((~df["cites_csik"]) & (~df["in_allowlist"])).sum()),
        },
        "filter_3_params": {
            "sentinels": sorted(cfg.abstracts.sentinels),
            "min_abstract_chars": cfg.abstracts.min_chars,
        },
        "filter_1_params": {
            "surname": cfg.citation.surname,
            "max_surname_edits": cfg.citation.max_surname_edits,
            "author_field_chars": cfg.citation.author_field_chars,
            "swapped_name_pattern": cfg.citation.swapped_name_pattern,
            "work_titles_file": _rel(cfg.citation.work_titles),
            "n_work_titles": len(work_titles),
        },
        "citation_rule_counts_all_records": rule_counts,
        "citation_rule_counts_kept": {
            k: int(v) for k, v in df.loc[df["pass_4"], "citation_rule"].value_counts().items()
        },
        "filter_4_params": {
            "key": "first-author surname; title key = normalised title minus leading 'reprint of' and trailing footnote digit",
            "year_tolerance": cfg.duplicates.year_tolerance,
            "title_similarity": cfg.duplicates.title_similarity,
            "keep_rule": "highest Cited by, then original order",
        },
        "sort": f"rank_dataframe: {RANK_SPEC}",
        "n_journals_allowlist": int(len(allowlist)),
        "scopus_q1_included": cfg.journals.scopus_q1_csv.exists(),
    }

    print("\nSummary:")
    for k in ("n_input_papers", "n_pass_filters_1_2", "n_removed_no_abstract",
              "n_removed_near_duplicate", "n_kept"):
        print(f"  {k:28s} {summary[k]:>6d}")

    if dry_run:
        print("\n[DRY RUN] no files written.")
        return

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    allowlist.to_csv(allowlist_csv, index=False)
    drop_log.to_csv(dropped_csv, index=False)
    kept_ranked.to_csv(out_csv, index=False)
    summary_json.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {_rel(out_csv)} ({len(kept_ranked)} papers, citation-ranked)")
    print(f"Wrote {_rel(dropped_csv)} ({len(drop_log)} rows)")
    print(f"Wrote {_rel(summary_json)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="flow",
                    help="Study name under config/curation/ or a YAML path (default: flow).")
    ap.add_argument("--dry-run", action="store_true", help="Compute and print everything; write nothing.")
    args = ap.parse_args()
    main(config=args.config, dry_run=args.dry_run)
