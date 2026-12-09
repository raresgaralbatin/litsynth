"""Curate the Csikszentmihalyi Scopus dataset — version 4 (2026-09-08).

Produces the analysis corpus from the supervisor's raw Scopus export. Four
filters are applied, with one recovery step in between, then the survivors are
written in canonical citation-rank order so that the row number IS the shared
``paper_id`` both project halves quote.

v3 adds the abstract-recovery step (3a) at the supervisor's request: instead
of dropping every record whose abstract Scopus failed to export, the missing
abstracts were looked up by hand at the publisher / Crossref / OpenAlex and
put back where one exists. The look-up is recorded row by row in
``data/curation/no_abstract_recovery.csv`` (status, source, note, text); this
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
    Csikszentmihalyi. Each reference in the ``References`` column is tested,
    after lower-casing and accent-stripping, against three rules; the first
    that fires is recorded with the matching reference as evidence:
      a. *surname* — a token in the author field (first ``AUTHOR_FIELD_CHARS``
         characters of the reference) is within ``MAX_SURNAME_EDITS``
         Levenshtein edits of ``csikszentmihalyi``. The export contains more
         than 50 spellings (czikszentmihalyi ×76, csikzentmihalyi ×68,
         csikszentimihalyi ×22, cziksentmihalyi, csikszentmihalhi, …); the v1–v3
         regex ``csikszentmih[aá]l?yi?`` matched none of these and wrongly
         removed 358 records.
      b. *swapped name* — the parsed author is "Mihaly C." (Scopus took the
         first name as the surname; 15 records).
      c. *work title* — the reference has no author and begins with one of the
         titles in ``data/curation/csikszentmihalyi_work_titles.txt``
         (11 records).
    A reference that mentions the surname only inside another author's title
    ("Barnett L., Play and intrinsic rewards: a reply to Csikszentmihalyi")
    matches none of the rules and does not count — the old regex counted it.

2.  **Journal quality** — ``Source title`` must normalise to a member of the
    union of FT50 ∪ ABS-Marketing ≥ 3 ∪ VHB-Marketing ≥ B ∪ Scopus-Q1-Marketing.

Filters 3–4 were added in v2 after two faults were found while writing the
report (see docs/report/04_data_and_preprocessing.md, Sections 4.3.3–4.3.4):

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
    known placeholder, or shorter than ``MIN_ABSTRACT_CHARS``, are dropped.
    (The 132 placeholder rows are the ONLY abstracts under 60 characters in
    the raw export — verified 2026-09-03.)

4.  **Near-duplicate records** — the same article indexed twice: a legacy
    JSTOR DOI (10.2307/…) beside the publisher's DOI (10.1177/…), DOIs that
    differ only in case, a DOI-less re-index next to the DOI'd record, an
    exact repeat, or a journal's "Reprint of …" republication. Candidates
    share a first-author surname and publication years within
    ``DUPLICATE_YEAR_TOLERANCE``; they are the same paper when their
    normalised titles are equal after dropping a leading "reprint of" and a
    trailing footnote digit, or when the titles' sequence-similarity ratio is
    at least ``DUPLICATE_TITLE_SIMILARITY``. The record with the HIGHER
    ``Cited by`` is kept (it is consistently the canonical one); the other is
    logged with a pointer to the kept row. 14 pairs on the v4 corpus.

Every excluded record — from all four filters — is written to ONE drop log
with its reason(s).

Outputs (all suffixed ``_v4``; v1–v3 files are frozen and never overwritten):
  - data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v4.csv
        Raw-export columns plus three provenance columns — ``Abstract source``
        ("scopus" or the recovery source), ``Citation match rule`` (a/b/c) and
        ``Citation match reference`` (the reference that satisfied filter 1) —
        in canonical citation-rank order
        (scripts/build_ranked_csik_csv.py::rank_dataframe). Row N == paper_id N.
  - data/curation/dropped_papers_v4.csv         every removed record + reason
  - data/curation/journal_allowlist.csv          the unified allowlist (unchanged)
  - data/curation/curation_summary_v4.json       counts for every stage

Inputs:
  - the raw Scopus export (never modified)
  - data/curation/no_abstract_recovery.csv      one row per placeholder record
        (EID, status, abstract_source, abstract, note). Hand-verified 2026-09-08.
  - data/curation/csikszentmihalyi_work_titles.txt   titles for filter 1 rule c

Usage:
    python scripts/curate_csikszentmihalyi.py --dry-run   # print, write nothing
    python scripts/curate_csikszentmihalyi.py             # write the v4 files
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from scripts.build_ranked_csik_csv import rank_dataframe  # noqa: E402  (single sort spec)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CURATION_VERSION = "v4"

SCOPUS_CSV = (
    project_root / "data" / "raw" / "csikszentmihalyi_source_enhanced"
    / "Scopus_13.05.2026_Referenced Csikszentmihalyi.csv"
)
FT50_XLSX = project_root / "data" / "ft50_abs.xlsx"
VHB_CSV = project_root / "data" / "curation" / "vhb_marketing_2024.csv"
SCOPUS_Q1_CSV = project_root / "data" / "curation" / "scopus_marketing_q1.csv"

CURATION_DIR = project_root / "data" / "curation"
OUT_CSV = SCOPUS_CSV.parent / f"csikszentmihalyi_curated_{CURATION_VERSION}.csv"
DROPPED_CSV = CURATION_DIR / f"dropped_papers_{CURATION_VERSION}.csv"
ALLOWLIST_CSV = CURATION_DIR / "journal_allowlist.csv"
SUMMARY_JSON = CURATION_DIR / f"curation_summary_{CURATION_VERSION}.json"

# Hand-verified look-up of every placeholder-abstract record (v3 input).
RECOVERY_CSV = CURATION_DIR / "no_abstract_recovery.csv"
# Only rows whose status starts with this are put back into the corpus.
RECOVERED_STATUS_PREFIX = "RECOVERED"

# Titles of the focal author's works, for filter 1 rule c (author-less references).
WORK_TITLES_TXT = CURATION_DIR / "csikszentmihalyi_work_titles.txt"

# Earlier artefacts — referenced only to assert we never overwrite them.
V1_OUT_CSV = SCOPUS_CSV.parent / "csikszentmihalyi_curated.csv"
V2_OUT_CSV = SCOPUS_CSV.parent / "csikszentmihalyi_curated_v2.csv"
V3_OUT_CSV = SCOPUS_CSV.parent / "csikszentmihalyi_curated_v3.csv"
FROZEN_OUT_CSVS = (V1_OUT_CSV, V2_OUT_CSV, V3_OUT_CSV)


# ---------------------------------------------------------------------------
# Filter parameters
# ---------------------------------------------------------------------------

# Strings a database writes INTO the abstract field to signal "no abstract".
# Mirrors src/preprocessing/pipeline.py::MISSING_ABSTRACT_SENTINELS.
MISSING_ABSTRACT_SENTINELS = {
    "[No abstract available]",
    "No abstract available",
    "Abstract not available",
}
# Secondary guard: any abstract shorter than this is not an abstract. On the
# raw export the 132 placeholder rows are the only rows below 60 characters.
MIN_ABSTRACT_CHARS = 60

# Filter 1 — citation check (see module docstring, rules a–c).
SURNAME = "csikszentmihalyi"
# Levenshtein edits allowed between an author-field token and the surname. The
# audit found genuine variants at distance 1–4 ("chickzentmihalyi" is 3,
# "czikzentmilhayi" is 4) and no non-Csikszentmihalyi token below 5.
MAX_SURNAME_EDITS = 4
# Scopus puts the author list first; the surname is always inside this window.
AUTHOR_FIELD_CHARS = 45
# Scopus mis-parse of "Mihaly Csikszentmihalyi" as surname "Mihaly", initial "C."
SWAPPED_NAME_RE = re.compile(r"(?:^|;\s*)mihaly c\.")

# Filter 4 — near-duplicate: same first-author surname, publication years
# within this tolerance (online-first vs print, or a same-volume reprint, land
# in adjacent years), and titles equal or at least this similar.
DUPLICATE_YEAR_TOLERANCE = 1
DUPLICATE_TITLE_SIMILARITY = 0.9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_title(s: object) -> str:
    """Lowercase, drop leading 'the', collapse non-alnum to spaces, strip."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\s*&\s*", " and ", s)
    s = re.sub(r"^the\s+", "", s)
    s = _NON_ALNUM.sub(" ", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


_OFFICIAL_PUB = re.compile(r"\s*(?::|,)?\s*official (?:publication|journal) of\b.*$", re.IGNORECASE)


def normalize_source_title(s: object) -> str:
    """normalize_title() plus one Scopus quirk: a source title occasionally
    carries a trailing "official publication of …" clause (one JAMS record)."""
    if not isinstance(s, str):
        return ""
    return normalize_title(_OFFICIAL_PUB.sub("", s))


def strip_accents(s: str) -> str:
    """Lower-case and drop diacritics (Csíkszentmihályi → csikszentmihalyi)."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def levenshtein(a: str, b: str) -> int:
    """Plain edit distance (insert / delete / substitute, unit cost)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_work_titles(path: Path = WORK_TITLES_TXT) -> list[str]:
    """Read the focal author's work titles (filter 1 rule c), normalised."""
    if not path.exists():
        raise FileNotFoundError(f"work-title list missing: {path}")
    titles = [re.sub(r"\s+", " ", strip_accents(line.strip()))
              for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")]
    if not titles:
        raise ValueError(f"{path.name} contains no titles")
    return titles


_AUTHOR_TOKEN = re.compile(r"[a-z]{10,22}")


def citation_match(refs: object, work_titles: list[str]) -> tuple[str, str]:
    """Filter 1. Return (rule, evidence) — rule ∈ {"surname", "swapped_name",
    "work_title", ""} — for the first reference that cites a work by the
    focal author. Rules are tried in that order over all references.

    References in a Scopus export are separated by "; ", as are the authors
    inside one reference, so splitting on "; " over-segments: a multi-author
    reference becomes one fragment per author, the last carrying the title.
    That is harmless for rules a and b (the surname token or "mihaly c." still
    heads its own fragment) and is what rule c relies on: a title-first
    fragment means the reference had no author in front of it.
    """
    if not isinstance(refs, str) or not refs.strip():
        return "", ""
    fragments = [f.strip() for f in strip_accents(refs).split("; ") if f.strip()]
    for frag in fragments:                                   # rule a — surname
        for tok in _AUTHOR_TOKEN.findall(frag[:AUTHOR_FIELD_CHARS]):
            if abs(len(tok) - len(SURNAME)) <= MAX_SURNAME_EDITS + 1 \
                    and levenshtein(tok, SURNAME) <= MAX_SURNAME_EDITS:
                return "surname", frag[:120]
    for frag in fragments:                                   # rule b — "Mihaly C."
        if SWAPPED_NAME_RE.search(frag[:80]):
            return "swapped_name", frag[:120]
    for frag in fragments:                                   # rule c — author-less title
        f = re.sub(r"\s+", " ", frag)
        for t in work_titles:
            if f == t or (f.startswith(t) and re.match(r"\s*[,;(]", f[len(t):])):
                return "work_title", frag[:120]
    return "", ""


def has_real_abstract(abstract: object) -> bool:
    """False for missing, placeholder, or implausibly short abstract text."""
    if not isinstance(abstract, str):
        return False
    text = abstract.strip()
    if not text or text in MISSING_ABSTRACT_SENTINELS:
        return False
    return len(text) >= MIN_ABSTRACT_CHARS


def load_abstract_recovery(path: Path = RECOVERY_CSV) -> pd.DataFrame:
    """Read the hand-verified recovery table, indexed by Scopus EID.

    Every placeholder record has one row. Columns used here: ``status``
    (``RECOVERED…`` rows are put back; anything else stays dropped),
    ``abstract`` (the recovered text) and ``abstract_source`` (where it came
    from). The file is the audit trail for the report; this function only
    validates it. Fails loudly on a malformed file rather than silently
    recovering nothing.
    """
    if not path.exists():
        raise FileNotFoundError(f"abstract recovery table missing: {path}")
    rec = pd.read_csv(path, dtype=str).fillna("")
    for col in ("EID", "status", "abstract", "abstract_source"):
        if col not in rec.columns:
            raise ValueError(f"{path.name} lacks required column {col!r}")
    if rec["EID"].duplicated().any():
        raise ValueError(f"{path.name} has duplicate EIDs")
    recovered = rec["status"].str.startswith(RECOVERED_STATUS_PREFIX)
    bad = rec[recovered & ~rec["abstract"].apply(has_real_abstract)]
    if len(bad):
        raise ValueError(
            f"{path.name}: {len(bad)} RECOVERED row(s) have no usable abstract text: "
            + ", ".join(bad["EID"])
        )
    return rec.set_index("EID")


def first_author_surname(authors: object) -> str:
    """'Brown S.P.; Cron W.L.' -> 'brown'. Scopus lists 'Surname Initials'."""
    if not isinstance(authors, str) or not authors.strip():
        return ""
    first = authors.split(";")[0].strip()
    return _NON_ALNUM.sub("", first.split(" ")[0].lower())


def _duplicate_title_key(title: object) -> str:
    """Normalised title with a leading "reprint of" and a trailing footnote
    digit removed — the two ways a re-indexed record's title was found to
    differ from the original's."""
    t = normalize_title(title)
    t = re.sub(r"^reprint of\s+", "", t)
    t = re.sub(r"\s\d$", "", t)
    return t


def find_near_duplicates(df: pd.DataFrame) -> pd.Series:
    """Map index-of-dropped-row → index-of-kept-row for near-duplicate records.

    Within each first-author surname, rows are ordered by ``Cited by``
    descending (ties: original order) and compared pairwise. A lower-ranked
    row is a duplicate of a higher-ranked one when their years differ by at
    most DUPLICATE_YEAR_TOLERANCE and their title keys are equal or their
    sequence-similarity ratio (difflib) is at least DUPLICATE_TITLE_SIMILARITY.
    The highest-cited record of a group is kept; every other member points to it.
    """
    from difflib import SequenceMatcher
    # helper columns get plain names: itertuples() renames underscore-prefixed ones
    work = df.assign(
        dup_key=df["Title"].apply(_duplicate_title_key),
        dup_fa=df["Authors"].apply(first_author_surname),
        dup_cited=pd.to_numeric(df["Cited by"], errors="coerce").fillna(0),
        dup_year=pd.to_numeric(df["Year"], errors="coerce"),
        dup_ord=range(len(df)),
    ).sort_values(["dup_cited", "dup_ord"], ascending=[False, True])
    dup_of: dict[int, int] = {}
    for _, grp in work.groupby("dup_fa", sort=False):
        if len(grp) < 2:
            continue
        rows = list(grp.itertuples())
        for a in range(len(rows)):
            if rows[a].Index in dup_of:
                continue
            for b in range(a + 1, len(rows)):
                if rows[b].Index in dup_of:
                    continue
                ra, rb = rows[a], rows[b]
                if pd.isna(ra.dup_year) or pd.isna(rb.dup_year) or abs(ra.dup_year - rb.dup_year) > DUPLICATE_YEAR_TOLERANCE:
                    continue
                same = ra.dup_key == rb.dup_key or \
                    SequenceMatcher(None, ra.dup_key, rb.dup_key).ratio() >= DUPLICATE_TITLE_SIMILARITY
                if same:
                    dup_of[rb.Index] = ra.Index
    return pd.Series(dup_of, dtype="object")


def build_allowlist() -> pd.DataFrame:
    """Return DataFrame: title, normalized_title, sources (semicolon-joined)."""
    entries: dict[str, dict] = {}

    def add(title: str, source: str) -> None:
        norm = normalize_title(title)
        if not norm:
            return
        if norm not in entries:
            entries[norm] = {"title": title.strip(), "normalized_title": norm, "sources": set()}
        entries[norm]["sources"].add(source)

    ft = pd.read_excel(FT50_XLSX, sheet_name="FT50 (2016)")
    for t in ft["Title"].dropna():
        add(str(t), "FT50")

    abs_df = pd.read_excel(FT50_XLSX, sheet_name="ABS Marketing (2024)")
    abs_filtered = abs_df[abs_df["Ranking 2024"].astype(str).isin(["3", "4", "4*"])]
    for t in abs_filtered["Title"].dropna():
        add(str(t), "ABS≥3")

    if VHB_CSV.exists():
        vhb = pd.read_csv(VHB_CSV)
        for t in vhb[vhb["Rating"].isin(["A+", "A", "B"])]["Title"].dropna():
            add(str(t), "VHB≥B")
    else:
        print(f"  WARN: VHB list not found at {VHB_CSV} — skipping")

    if SCOPUS_Q1_CSV.exists():
        q1 = pd.read_csv(SCOPUS_Q1_CSV)
        title_col = next(
            (c for c in q1.columns if c.lower() in ("title", "journal", "name", "source title")),
            None,
        )
        if title_col is None:
            print(f"  WARN: {SCOPUS_Q1_CSV} has no title-like column; skipping Q1")
        else:
            for t in q1[title_col].dropna():
                add(str(t), "ScopusQ1")
    else:
        print(f"  NOTE: Scopus Q1 list not found at {SCOPUS_Q1_CSV}")

    rows = [{
        "title": e["title"],
        "normalized_title": e["normalized_title"],
        "sources": ";".join(sorted(e["sources"])),
        "n_sources": len(e["sources"]),
    } for e in entries.values()]
    return pd.DataFrame(rows).sort_values("title").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dry_run: bool = False) -> None:
    assert OUT_CSV not in FROZEN_OUT_CSVS, "refusing to overwrite an earlier curated corpus"
    CURATION_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Curation {CURATION_VERSION}{'  [DRY RUN — nothing will be written]' if dry_run else ''}")
    print("\nBuilding journal allowlist …")
    allowlist = build_allowlist()
    print(f"  {len(allowlist)} unique journals across all rankings")

    print(f"\nLoading Scopus corpus from {SCOPUS_CSV.relative_to(project_root)} …")
    df = pd.read_csv(SCOPUS_CSV, encoding="utf-8-sig", low_memory=False)
    n_input = len(df)
    print(f"  {n_input} papers loaded")

    # ---- Filter 1: citation check ------------------------------------------
    work_titles = load_work_titles()
    matches = df["References"].apply(lambda r: citation_match(r, work_titles))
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
    recovery = load_abstract_recovery()
    df["Abstract source"] = "scopus"
    df["recovery_status"] = ""
    placeholder = df["pass_1_2"] & ~df["Abstract"].apply(has_real_abstract)
    n_placeholder = int(placeholder.sum())
    n_recovered = 0
    for idx in df.index[placeholder]:
        eid = df.at[idx, "EID"]
        if eid not in recovery.index:
            continue  # not looked up → stays a placeholder → dropped by filter 3
        row = recovery.loc[eid]
        df.at[idx, "recovery_status"] = row["status"]
        if row["status"].startswith(RECOVERED_STATUS_PREFIX):
            df.at[idx, "Abstract"] = row["abstract"]
            df.at[idx, "Abstract source"] = row["abstract_source"]
            n_recovered += 1
    n_not_looked_up = int((placeholder & (df["recovery_status"] == "")).sum())
    print(f"Step 3a — abstract recovery:                 {n_recovered:5d} of {n_placeholder} "
          f"placeholder abstracts recovered ({n_not_looked_up} not in recovery table)")

    # ---- Filter 3: abstract present (on the survivors of 1+2, after 3a) ----
    df["has_abstract"] = df["Abstract"].apply(has_real_abstract)
    df["pass_3"] = df["pass_1_2"] & df["has_abstract"]
    n_no_abstract = int((df["pass_1_2"] & ~df["has_abstract"]).sum())
    n_pass_3 = int(df["pass_3"].sum())
    print(f"Filter 3 — abstract present:                 {n_pass_3:5d} kept  "
          f"({n_no_abstract} placeholder/short abstracts removed)")

    # ---- Filter 4: near-duplicates (on the survivors of 1-3) ---------------
    survivors = df[df["pass_3"]]
    dup_of = find_near_duplicates(survivors)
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

    def duplicate_kind(r: pd.Series) -> str:
        """Classify a near-duplicate pair for the report (empty for non-duplicates)."""
        if pd.isna(r["duplicate_of"]):
            return ""
        kept = df.loc[r["duplicate_of"]]
        d_doi = r["DOI"].strip() if isinstance(r["DOI"], str) else ""
        k_doi = kept["DOI"].strip() if isinstance(kept["DOI"], str) else ""
        if str(r["Title"]).lower().startswith("reprint of"):
            return "journal_reprint"
        if d_doi and k_doi and d_doi.lower() == k_doi.lower():
            return "identical_doi" if d_doi == k_doi else "doi_case_variant"
        if not d_doi or not k_doi:
            return "doi_less_reindex"
        if d_doi.startswith("10.2307") != k_doi.startswith("10.2307"):
            return "legacy_jstor_vs_publisher_doi"
        return "two_publisher_dois"

    dropped = df[~df["pass_4"]].copy()
    dropped["drop_reasons"] = dropped.apply(reasons, axis=1)
    dropped["duplicate_kind"] = dropped.apply(duplicate_kind, axis=1)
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
        "curation_version": CURATION_VERSION,
        "input_csv": str(SCOPUS_CSV.relative_to(project_root)),
        "output_csv": str(OUT_CSV.relative_to(project_root)),
        "drop_log": str(DROPPED_CSV.relative_to(project_root)),
        "n_input_papers": n_input,
        "n_cites_csik": n_cites,
        "n_in_allowlist": n_journal,
        "n_pass_filters_1_2": n_pass_12,
        "n_placeholder_abstract_scopus": n_placeholder,
        "n_abstract_recovered": n_recovered,
        "n_placeholder_not_in_recovery_table": n_not_looked_up,
        "recovery_table": str(RECOVERY_CSV.relative_to(project_root)),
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
            "sentinels": sorted(MISSING_ABSTRACT_SENTINELS),
            "min_abstract_chars": MIN_ABSTRACT_CHARS,
        },
        "filter_1_params": {
            "surname": SURNAME,
            "max_surname_edits": MAX_SURNAME_EDITS,
            "author_field_chars": AUTHOR_FIELD_CHARS,
            "swapped_name_pattern": SWAPPED_NAME_RE.pattern,
            "work_titles_file": str(WORK_TITLES_TXT.relative_to(project_root)),
            "n_work_titles": len(work_titles),
        },
        "citation_rule_counts_all_records": rule_counts,
        "citation_rule_counts_kept": {
            k: int(v) for k, v in df.loc[df["pass_4"], "citation_rule"].value_counts().items()
        },
        "filter_4_params": {
            "key": "first-author surname; title key = normalised title minus leading 'reprint of' and trailing footnote digit",
            "year_tolerance": DUPLICATE_YEAR_TOLERANCE,
            "title_similarity": DUPLICATE_TITLE_SIMILARITY,
            "keep_rule": "highest Cited by, then original order",
        },
        "sort": "rank_dataframe: Cited by DESC, References_count DESC, Year DESC, DOI ASC, Title ASC",
        "n_journals_allowlist": int(len(allowlist)),
        "scopus_q1_included": SCOPUS_Q1_CSV.exists(),
    }

    print("\nSummary:")
    for k in ("n_input_papers", "n_pass_filters_1_2", "n_removed_no_abstract",
              "n_removed_near_duplicate", "n_kept"):
        print(f"  {k:28s} {summary[k]:>6d}")

    if dry_run:
        print("\n[DRY RUN] no files written.")
        return

    allowlist.to_csv(ALLOWLIST_CSV, index=False)
    drop_log.to_csv(DROPPED_CSV, index=False)
    kept_ranked.to_csv(OUT_CSV, index=False)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {OUT_CSV.relative_to(project_root)} ({len(kept_ranked)} papers, citation-ranked)")
    print(f"Wrote {DROPPED_CSV.relative_to(project_root)} ({len(drop_log)} rows)")
    print(f"Wrote {SUMMARY_JSON.relative_to(project_root)}")
    print("\nEarlier corpora untouched: " + ", ".join(p.name for p in FROZEN_OUT_CSVS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="Compute and print everything; write nothing.")
    main(dry_run=ap.parse_args().dry_run)
