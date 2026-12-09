"""Which export should the Wilden (2018) replication corpus come from?

Compares the candidate sources on the same criteria, so the choice rests on measured
properties rather than on which file happened to be exported first:

  Scopus       data/raw/wilden/scopus_secondary_article/  citing list of the March (1991)
               secondary document, document type Article, 1991–2016
  WoS xlsx     data/raw/wilden/wilden_march1991.xlsx             Web of Science, same query, 1991–2016
  WoS plain    data/raw/wilden/wos_txt/*.txt      Web of Science, field-tagged export of
               the same query (all years), filtered here to 1991–2016

Each candidate goes through the curation of Section 4.2 — records without an abstract removed,
then duplicate records removed — using the same functions as the corpus scripts. For each we
report size, abstract coverage, whether reference lists are present (bibliographic coupling
needs them), how many of the reference lists verifiably cite March (1991), how many of the 102
publications of the paper's Appendix A3 are contained, and the overlap with the other candidate.

Output: data/curation/wilden/wilden_source_decision.md

Usage: python scripts/replication/wilden_source_decision.py
"""

from __future__ import annotations

import glob
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from compare_wilden_to_published import (  # noqa: E402
    count_references,
    has_abstract,
    match_corpus,
    md_table,
    parse_appendix_a3,
)

from litsynth.curation import load_curation_config
from litsynth.curation.duplicates import find_near_duplicates
from litsynth.paths import PROJECT_ROOT

# The same duplicate rule as the corpus (config/curation/wilden.yaml).
DUPLICATES = load_curation_config("wilden").duplicates

SCOPUS_GLOB = "data/raw/wilden/scopus_secondary_article/*.csv"
WOS_XLSX = PROJECT_ROOT / "data" / "raw" / "wilden" / "wilden_march1991.xlsx"
WOS_PLAIN_GLOB = "data/raw/wilden/wos_txt/savedrecs_*.txt"
OUT_MD = PROJECT_ROOT / "data" / "curation" / "wilden" / "wilden_source_decision.md"
PERIOD = (1991, 2016)

# Field-tagged Web of Science records: two-letter tag, continuation lines indented.
WOS_TAGS = {"AU": "Authors", "TI": "Title", "PY": "Year", "AB": "Abstract", "SO": "Source title",
            "CR": "References", "DT": "Document Type", "TC": "Cited by", "DI": "DOI", "UT": "EID"}


def parse_wos_plain(paths: list[str]) -> pd.DataFrame:
    """Read a field-tagged Web of Science export into the same column names as the xlsx."""
    records, current, tag = [], {}, None
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if line.startswith("ER"):
                if current:
                    records.append(current)
                current, tag = {}, None
            elif re.match(r"^[A-Z][A-Z0-9] ", line):
                tag = line[:2]
                if tag in WOS_TAGS:
                    current[WOS_TAGS[tag]] = line[3:].strip()
            elif line.startswith("   ") and tag in WOS_TAGS and WOS_TAGS[tag] in current:
                joiner = "; " if tag in {"AU", "CR"} else " "
                current[WOS_TAGS[tag]] += joiner + line.strip()
    df = pd.DataFrame(records)
    df["Year"] = pd.to_numeric(df.get("Year"), errors="coerce")
    df["Cited by"] = pd.to_numeric(df.get("Cited by"), errors="coerce")
    return df


def cites_march_scopus(refs: object) -> bool:
    """One Scopus reference string names March, 1991 and exploration/exploitation."""
    if not isinstance(refs, str):
        return False
    return any("march" in r.lower() and "1991" in r and ("explor" in r.lower() or "exploit" in r.lower())
               for r in refs.split("; "))


def cites_march_wos(refs: object) -> bool:
    """One Web of Science reference string names March 1991 in Organization Science.

    WoS abbreviates references ("March JG, 1991, ORGAN SCI, V2, P71"), so the journal
    abbreviation stands in for the title that the Scopus test can use.
    """
    if not isinstance(refs, str):
        return False
    for r in refs.split("; "):
        rl = r.lower()
        if "march" in rl and "1991" in rl and ("organ sci" in rl or "explor" in rl):
            return True
    return False


def norm_title(s: object) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def curate(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Apply Section 4.2: drop records without an abstract, then duplicate records."""
    df = df.copy()
    keep = has_abstract(df["Abstract"]) if "Abstract" in df else pd.Series(False, index=df.index)
    n_no_abstract = int((~keep).sum())
    step = df[keep].copy()
    for col in ("Title", "Authors", "Cited by", "Year"):
        if col not in step:
            step[col] = None
    dup_of = find_near_duplicates(step, DUPLICATES)
    n_dup = len(dup_of)
    return step.drop(index=list(dup_of.index)), n_no_abstract, n_dup


def keyset(df: pd.DataFrame) -> set[str]:
    """DOI where present, otherwise a normalised title, for cross-corpus overlap."""
    out = set()
    for doi, title in zip(df.get("DOI", pd.Series(dtype=object)), df["Title"]):
        d = str(doi).strip().lower() if isinstance(doi, str) and str(doi).strip() else ""
        out.add(d if d else "T:" + norm_title(title))
    return out


def main() -> int:
    a3 = parse_appendix_a3()

    scopus_raw = pd.read_csv(glob.glob(str(PROJECT_ROOT / SCOPUS_GLOB))[0], encoding="utf-8-sig", low_memory=False)
    wos_xlsx = pd.read_excel(WOS_XLSX).rename(columns={
        "Article Title": "Title", "Publication Year": "Year", "Source Title": "Source title",
        "Times Cited, WoS Core": "Cited by", "Cited References": "References"})
    plain = parse_wos_plain(sorted(glob.glob(str(PROJECT_ROOT / WOS_PLAIN_GLOB))))
    lo, hi = PERIOD
    plain_period = plain[plain["Year"].between(lo, hi)]

    candidates = []
    for name, raw, style, cites_fn in [
        ("Scopus (used)", scopus_raw, "scopus", cites_march_scopus),
        ("Web of Science, spreadsheet export", wos_xlsx, "wos", cites_march_wos),
        ("Web of Science, field-tagged export", plain_period, "wos", cites_march_wos),
    ]:
        cur, n_no_abs, n_dup = curate(raw)
        refs = raw["References"] if "References" in raw else pd.Series(dtype=object)
        has_refs = refs.notna() & (refs.astype(str).str.strip() != "")
        m = match_corpus(a3, cur, style, "Authors", "Year", "Cited by")
        ref_counts = count_references(refs[has_refs], style) if has_refs.any() else pd.Series(dtype=float)
        candidates.append({
            "name": name, "raw": raw, "cur": cur, "n_raw": len(raw), "n_cur": len(cur),
            "n_no_abs": n_no_abs, "n_dup": n_dup,
            "abs_pct": 100 * has_abstract(raw["Abstract"]).mean() if "Abstract" in raw else 0.0,
            "refs_pct": 100 * has_refs.mean() if len(has_refs) else 0.0,
            "refs_median": int(ref_counts.median()) if len(ref_counts) else 0,
            "verified_pct": 100 * raw["References"].map(cites_fn).mean() if len(has_refs) and has_refs.any() else None,
            "a3": int(m["matched"].sum()),
            "doc_types": (raw["Document Type"].astype(str).str.split(";").str[0].str.strip().value_counts()
                          if "Document Type" in raw else pd.Series(dtype=int)),
        })

    L: list[str] = [
        "# Which export should the Wilden replication corpus come from?", "",
        "Generated by `scripts/replication/wilden_source_decision.py`. Every candidate is put through the curation of "
        "Section 4.2 (records without an abstract removed, then duplicate records) with the same code, and "
        "measured on the same criteria.", "",
        md_table([
            {"Criterion": "Records retrieved (1991–2016)", **{c["name"]: f"{c['n_raw']:,}" for c in candidates}},
            {"Criterion": "Records after curation", **{c["name"]: f"{c['n_cur']:,}" for c in candidates}},
            {"Criterion": "Removed: no abstract", **{c["name"]: f"{c['n_no_abs']:,}" for c in candidates}},
            {"Criterion": "Removed: duplicate records", **{c["name"]: f"{c['n_dup']:,}" for c in candidates}},
            {"Criterion": "Abstract coverage, as retrieved", **{c["name"]: f"{c['abs_pct']:.1f}%" for c in candidates}},
            {"Criterion": "Records carrying a reference list", **{c["name"]: f"{c['refs_pct']:.1f}%" for c in candidates}},
            {"Criterion": "Median references per record", **{c["name"]: (f"{c['refs_median']}" if c["refs_median"] else "—") for c in candidates}},
            {"Criterion": "Reference list verifiably cites March (1991)",
             **{c["name"]: (f"{c['verified_pct']:.1f}%" if c["verified_pct"] is not None else "cannot be checked") for c in candidates}},
            {"Criterion": "Publications of Appendix A3 contained (of 102)",
             **{c["name"]: f"{c['a3']} ({100*c['a3']/len(a3):.0f}%)" for c in candidates}},
            {"Criterion": "Bibliographic coupling possible",
             **{c["name"]: ("yes" if c["refs_pct"] > 50 else "**no** — the reference column is empty") for c in candidates}},
        ]), "",
        "**Document types retrieved.** The Scopus export was filtered to Article at export; the Web of Science "
        "exports were not, which is why they carry review articles and proceedings papers — as the reference "
        "study's own corpus does.", "",
        md_table([{"Export": c["name"],
                   "Document types": ", ".join(f"{k} {v:,}" for k, v in c["doc_types"].head(4).items()) or "Article only (filtered at export)"}
                  for c in candidates]), "",
    ]

    scopus, xlsx, plain_c = candidates[0], candidates[1], candidates[2]
    k_scopus, k_plain = keyset(scopus["cur"]), keyset(plain_c["cur"])
    shared = k_scopus & k_plain
    L += [
        "## Overlap between the two usable candidates", "",
        f"- Records in both, matched by DOI or normalised title: **{len(shared):,}**.",
        f"- Share of the Scopus corpus also in the Web of Science corpus: {100*len(shared)/len(k_scopus):.1f}%.",
        f"- Share of the Web of Science corpus also in the Scopus corpus: {100*len(shared)/len(k_plain):.1f}%.", "",
        "## Reading", "",
        "- The spreadsheet export cannot be used: its reference column is empty, so the citation half of the "
        "project has nothing to work with. Only the field-tagged Web of Science export and the Scopus export "
        "carry reference lists.",
        f"- The Web of Science export contains more of what the reference study actually analysed "
        f"({plain_c['a3']} of {len(a3)} Appendix A3 publications against {scopus['a3']} for Scopus), because it "
        f"is the same database and is not restricted to document type Article.",
        f"- The two usable candidates are close in size after curation ({scopus['n_cur']:,} against "
        f"{plain_c['n_cur']:,}) and share {100*len(shared)/len(k_scopus):.0f}% of the Scopus corpus, but they "
        f"are not interchangeable: the Web of Science export keeps review articles and book chapters, which "
        f"is why it holds more of Appendix A3, while the Scopus export carries longer, unabbreviated reference "
        f"strings whose citation of March (1991) can be checked directly ({scopus['verified_pct']:.1f}%).", "",
    ]

    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {OUT_MD.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
