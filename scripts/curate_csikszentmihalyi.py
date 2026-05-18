"""Curate the Csikszentmihalyi Scopus dataset per supervisor's criteria.

Two filters applied per paper, both must pass:

1.  **Citation check** — the paper must actually cite at least one work by
    Mihaly Csikszentmihalyi. We look for "csikszentmihalyi" (case-insensitive)
    inside the References column.

2.  **Journal quality filter** — the paper's Source title must match a journal
    in the union of these reference lists:
      - FT50 ranking (`data/ft50_abs.xlsx`, sheet "FT50 (2016)")
      - ABS Marketing 2024 with rank ≥ 3 (`data/ft50_abs.xlsx`, sheet "ABS Marketing (2024)")
      - VHB Marketing 2024 with rank A+/A/B (`data/curation/vhb_marketing_2024.csv`)
      - Scopus Marketing Q1 (`data/curation/scopus_marketing_q1.csv`, optional —
        export manually from https://www.scimagojr.com/journalrank.php?category=1406
        and drop in that path; the script picks it up automatically)

Output:
  - `data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv`
        Curated Scopus CSV with the same columns as the source (so the
        existing ScopusLoader reads it without modification).
  - `data/curation/dropped_papers.csv`
        Log of every removed paper with the reason(s).
  - `data/curation/journal_allowlist.csv`
        The unified allowlist (title, normalized_title, sources).
  - `data/curation/curation_summary.json`
        Counts + filter statistics.

Usage:
    python scripts/curate_csikszentmihalyi.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCOPUS_CSV = (
    project_root / "data" / "raw" / "csikszentmihalyi_source_enhanced"
    / "Scopus_13.05.2026_Referenced Csikszentmihalyi.csv"
)
FT50_XLSX  = project_root / "data" / "ft50_abs.xlsx"
VHB_CSV    = project_root / "data" / "curation" / "vhb_marketing_2024.csv"
SCOPUS_Q1_CSV = project_root / "data" / "curation" / "scopus_marketing_q1.csv"

CURATION_DIR = project_root / "data" / "curation"
OUT_CSV      = SCOPUS_CSV.parent / "csikszentmihalyi_curated.csv"
DROPPED_CSV  = CURATION_DIR / "dropped_papers.csv"
ALLOWLIST_CSV = CURATION_DIR / "journal_allowlist.csv"
SUMMARY_JSON = CURATION_DIR / "curation_summary.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

def normalize_title(s: str) -> str:
    """Lowercase, drop leading 'the', collapse non-alnum to spaces, strip."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\s*&\s*", " and ", s)
    s = re.sub(r"^the\s+", "", s)
    s = _NON_ALNUM.sub(" ", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


# Citation check — author name has a known set of variant spellings.
# We match the substring case-insensitively. References field is a long string
# of comma-separated citations in Scopus exports.
CSIK_PATTERNS = [
    re.compile(r"csikszentmih[aá]l?yi?", re.IGNORECASE),
]

def cites_csikszentmihalyi(refs: object) -> bool:
    if not isinstance(refs, str) or not refs.strip():
        return False
    return any(p.search(refs) for p in CSIK_PATTERNS)


# ---------------------------------------------------------------------------
# Allowlist builder
# ---------------------------------------------------------------------------

def build_allowlist() -> pd.DataFrame:
    """Return DataFrame: title, normalized_title, sources (semicolon-joined)."""
    entries: dict[str, dict] = {}   # keyed by normalized_title

    def add(title: str, source: str) -> None:
        norm = normalize_title(title)
        if not norm:
            return
        if norm not in entries:
            entries[norm] = {"title": title.strip(), "normalized_title": norm, "sources": set()}
        entries[norm]["sources"].add(source)

    # FT50 (always 50 entries, "Title" column)
    ft = pd.read_excel(FT50_XLSX, sheet_name="FT50 (2016)")
    for t in ft["Title"].dropna():
        add(str(t), "FT50")

    # ABS Marketing ≥ 3 (ranks 3, 4, 4*)
    abs_df = pd.read_excel(FT50_XLSX, sheet_name="ABS Marketing (2024)")
    abs_filtered = abs_df[abs_df["Ranking 2024"].astype(str).isin(["3", "4", "4*"])]
    for t in abs_filtered["Title"].dropna():
        add(str(t), "ABS≥3")

    # VHB Marketing ≥ B (A+, A, B)
    if VHB_CSV.exists():
        vhb = pd.read_csv(VHB_CSV)
        vhb_filtered = vhb[vhb["Rating"].isin(["A+", "A", "B"])]
        for t in vhb_filtered["Title"].dropna():
            add(str(t), "VHB≥B")
    else:
        print(f"  WARN: VHB list not found at {VHB_CSV} — skipping")

    # Scopus Marketing Q1 (optional — if user has exported it)
    if SCOPUS_Q1_CSV.exists():
        q1 = pd.read_csv(SCOPUS_Q1_CSV)
        # Auto-detect the title column (Scopus exports use "Title")
        title_col = next((c for c in q1.columns if c.lower() in ("title", "journal", "name", "source title")), None)
        if title_col is None:
            print(f"  WARN: {SCOPUS_Q1_CSV} has no title-like column; skipping Q1")
        else:
            for t in q1[title_col].dropna():
                add(str(t), "ScopusQ1")
    else:
        print(f"  NOTE: Scopus Q1 list not found at {SCOPUS_Q1_CSV}")
        print(f"        Export Q1 marketing journals from SCImago manually as CSV and re-run.")

    # Materialise
    rows = []
    for e in entries.values():
        rows.append({
            "title": e["title"],
            "normalized_title": e["normalized_title"],
            "sources": ";".join(sorted(e["sources"])),
            "n_sources": len(e["sources"]),
        })
    df = pd.DataFrame(rows).sort_values("title").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    CURATION_DIR.mkdir(parents=True, exist_ok=True)

    print("Building journal allowlist …")
    allowlist = build_allowlist()
    allowlist.to_csv(ALLOWLIST_CSV, index=False)
    print(f"  {len(allowlist)} unique journals across all rankings")
    print(f"  → {ALLOWLIST_CSV.relative_to(project_root)}")

    print(f"\nLoading Scopus corpus from {SCOPUS_CSV.relative_to(project_root)} …")
    df = pd.read_csv(SCOPUS_CSV, encoding="utf-8-sig", low_memory=False)
    print(f"  {len(df)} papers loaded")

    # Filter 1: citation check
    df["cites_csik"] = df["References"].apply(cites_csikszentmihalyi)
    n_cites = df["cites_csik"].sum()
    print(f"\nFilter 1 — Citation to Csikszentmihalyi: {n_cites}/{len(df)} pass")

    # Filter 2: journal allowlist
    allow_set = set(allowlist["normalized_title"])
    df["source_norm"] = df["Source title"].apply(normalize_title)
    df["in_allowlist"] = df["source_norm"].isin(allow_set)
    n_journal = df["in_allowlist"].sum()
    print(f"Filter 2 — Journal in allowlist:           {n_journal}/{len(df)} pass")

    # Combined
    df["keep"] = df["cites_csik"] & df["in_allowlist"]
    n_keep = df["keep"].sum()
    print(f"\nBoth filters:                              {n_keep}/{len(df)} kept")

    # Drop log
    dropped = df[~df["keep"]].copy()
    dropped["drop_reasons"] = dropped.apply(
        lambda r: ";".join(
            (["no_csik_citation"] if not r["cites_csik"] else [])
            + (["journal_not_in_allowlist"] if not r["in_allowlist"] else [])
        ),
        axis=1,
    )
    drop_log = dropped[[
        "Title", "Source title", "Year", "DOI", "EID", "drop_reasons",
    ]].rename(columns={"Source title": "Source"})
    drop_log.to_csv(DROPPED_CSV, index=False)
    print(f"\nDrop log: {DROPPED_CSV.relative_to(project_root)} ({len(drop_log)} rows)")

    # Reasons breakdown
    reason_counts = {
        "dropped_total":               int(len(dropped)),
        "no_csik_citation_only":       int(((~df["cites_csik"]) & df["in_allowlist"]).sum()),
        "journal_only":                int((df["cites_csik"] & (~df["in_allowlist"])).sum()),
        "both_reasons":                int(((~df["cites_csik"]) & (~df["in_allowlist"])).sum()),
    }
    print("\nDrop reason breakdown:")
    for k, v in reason_counts.items():
        print(f"  {k:35s} {v:>6d}")

    # Curated dataset
    kept = df[df["keep"]].drop(columns=["cites_csik", "source_norm", "in_allowlist", "keep"])
    kept.to_csv(OUT_CSV, index=False)
    print(f"\nCurated dataset: {OUT_CSV.relative_to(project_root)} ({len(kept)} papers)")

    # Top kept journals (sanity check)
    top_journals = kept["Source title"].value_counts().head(15)
    print("\nTop 15 journals in curated dataset:")
    for src, n in top_journals.items():
        print(f"  {n:>4d}  {src}")

    # Summary JSON
    summary = {
        "input_csv":        str(SCOPUS_CSV.relative_to(project_root)),
        "output_csv":       str(OUT_CSV.relative_to(project_root)),
        "drop_log":         str(DROPPED_CSV.relative_to(project_root)),
        "n_input_papers":   int(len(df)),
        "n_cites_csik":     int(n_cites),
        "n_in_allowlist":   int(n_journal),
        "n_kept":           int(n_keep),
        "n_dropped":        int(len(dropped)),
        "drop_reasons":     reason_counts,
        "n_journals_allowlist": int(len(allowlist)),
        "scopus_q1_included": SCOPUS_Q1_CSV.exists(),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary: {SUMMARY_JSON.relative_to(project_root)}")


if __name__ == "__main__":
    main()
