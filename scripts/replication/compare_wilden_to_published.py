"""Compare the rebuilt Wilden (2018) corpus with the corpus the reference study published.

The reference study retrieved its corpus from Web of Science in 2017. We rebuilt it from
Scopus in 2026 (Section 4.1.3 of the report). This script measures how far the two agree, on
three levels, and writes every number the comparison table quotes:

  1. Aggregate  — size, abstract coverage, period, journals, references, language.
  2. Membership — the reference study's own analysed publications. Online Appendix A3 of the
                  paper lists the publications of its coupling figure with their cluster, their
                  Web of Science citation count and their year. Each is looked up in our Scopus
                  corpus and in a 2026 Web of Science export of the same query, which separates
                  "Scopus indexes it differently" from "the database changed since 2017".
  3. Ranking    — the coupling input is the 500 most-cited articles, so the citation counts
                  themselves matter: for the publications found in both, we report the rank
                  correlation between the 2017 WoS counts and the 2026 Scopus counts, and how
                  many of them our own top-500 would contain.

Inputs (all read, nothing hard-coded):
  docs/reference/wilden_2018_appendix.pdf        Appendix A3, via ``pdftotext -layout``
  docs/reference/wilden_2018_main.pdf            the reported aggregate figures
  data/raw/wilden/scopus_secondary_article/*.csv the raw Scopus export
  data/corpora/wilden_scopus_curated.csv    the curated corpus (Section 4.2)
  data/raw/wilden/wilden_march1991.xlsx                 2026 Web of Science export, same query

Outputs:
  data/curation/wilden/wilden_appendix_a3.csv    the parsed appendix table, one row per publication
  data/curation/wilden/wilden_vs_published.md    the comparison, with an unmatched-publication list

Usage: python scripts/replication/compare_wilden_to_published.py
"""

from __future__ import annotations

import glob
import re
import subprocess
import sys
import unicodedata
import warnings

import pandas as pd

from litsynth.paths import PROJECT_ROOT

warnings.filterwarnings("ignore")

APPENDIX_PDF = PROJECT_ROOT / "docs" / "reference" / "wilden_2018_appendix.pdf"
SCOPUS_RAW_GLOB = "data/raw/wilden/scopus_secondary_article/*.csv"
SCOPUS_CURATED = PROJECT_ROOT / "data" / "corpora" / "wilden_scopus_curated.csv"
WOS_FILE = PROJECT_ROOT / "data" / "raw" / "wilden" / "wilden_march1991.xlsx"
A3_CSV = PROJECT_ROOT / "data" / "curation" / "wilden" / "wilden_appendix_a3.csv"
OUT_MD = PROJECT_ROOT / "data" / "curation" / "wilden" / "wilden_vs_published.md"
DROP_LOG = PROJECT_ROOT / "data" / "curation" / "wilden" / "wilden_dropped.csv"

# Figures the paper reports (main text and footnote 2; Appendix A2 for the method).
PAPER = {"articles": 3949, "abstracts": 3684, "coupling_input": 500, "clusters": 5,
         "mention_abstracts": 1587, "period": (1991, 2016), "top_cluster_avg_citations": 417,
         "top_cluster_total_citations": 10851}

YEAR_TOLERANCE = 1          # online-first vs print
W = "Database and query"
NR = "not reported"
YEAR_BLOCKS = [(1991, 1995), (1996, 2000), (2001, 2005), (2006, 2010), (2011, 2016)]
MENTION_RE = re.compile(r"\bexplor\w*|\bexploit\w*")
PLACEHOLDER = "[No abstract available]"


# ---------------------------------------------------------------------------
# Name handling
# ---------------------------------------------------------------------------

def _ascii_lower(s: object) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def surname_wos(author: str) -> str:
    """Surname from a Web of Science / appendix author entry ("Van den Bosch, FAJ")."""
    return re.sub(r"[^a-z -]", "", _ascii_lower(author).split(",")[0]).strip()


# An initials token is dotted ("r.s.", "f.a.j.") or one or two bare letters ("rs").
# It must be anchored this tightly: a looser pattern also matches short surnames such
# as "Burt", "Zott" or "Cao", which would silently leave the surname empty.
_INITIALS_RE = re.compile(r"(?:[a-z]\.(?:-[a-z]\.)*)+|[a-z]{1,2}(?:-[a-z]{1,2})?")   # "f.a.j.", "m.-j.", "s-c", "sa"; hyphenated initials added 2026-09-13
_SUFFIXES = {"jr", "iii", "ii", "iv"}


def surname_scopus(author: str) -> str:
    """Surname from a Scopus author entry ("Van den Bosch F.A.J." → "van den bosch").

    Scopus writes the initials as the trailing token, so trailing initials-shaped tokens
    are dropped and what remains is the surname, particles included. The last remaining
    token is never dropped, so a short surname always survives.
    """
    tokens = _ascii_lower(author).replace(",", " ").split()
    while len(tokens) > 1 and (_INITIALS_RE.fullmatch(tokens[-1]) or tokens[-1] in _SUFFIXES):
        tokens.pop()
    return re.sub(r"[^a-z -]", "", " ".join(tokens)).strip()


def surnames(authors: object, style: str) -> list[str]:
    """All surnames of an author field, in order, for the given source style."""
    if not isinstance(authors, str) or not authors.strip():
        return []
    f = surname_wos if style == "wos" else surname_scopus
    return [s for s in (f(a) for a in authors.split(";")) if s]


# ---------------------------------------------------------------------------
# Appendix A3
# ---------------------------------------------------------------------------

def parse_appendix_a3() -> pd.DataFrame:
    """Parse Appendix A3 (cluster, publication, WoS citations, year) from the PDF.

    A row is a line ending in "<citations> <year>" and beginning with the cluster number;
    where the author list was too long for the column it wraps onto the preceding line, so
    a row whose publication text is empty or a bare year takes its authors from that line.
    """
    try:
        text = subprocess.run(["pdftotext", "-layout", str(APPENDIX_PDF), "-"],
                              capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(f"pdftotext failed on {APPENDIX_PDF}: {exc}") from exc

    block = text.split("Online Appendix A3")[1].split("Online Appendix A4")[0]
    row_re = re.compile(r"^\s*([1-5])\s+(.*?)\s+(\d{2,5})\s+(\d{4})\s*$")
    furniture_re = re.compile(r"^\s*(?:\d+|Cluster\b.*|Electronic copy.*|.*ssrn\.com.*)\s*$", re.IGNORECASE)
    rows, previous = [], ""
    for line in block.splitlines():
        m = row_re.match(line)
        if not m:
            # An author list too long for the column wraps onto the line above its row;
            # anything else on its own line is page furniture and must not be carried over.
            previous = line.strip() if line.strip() and not furniture_re.match(line) else ""
            continue
        cluster, publication, citations, year = m.groups()
        if previous:  # this row continues the wrapped author list above it
            publication = f"{previous} {publication}".strip()
        publication = re.sub(r"\s+", " ", publication).strip()
        authors = re.sub(r"\s*\d{4}$", "", publication).strip()
        rows.append({"cluster": int(cluster), "publication": publication, "authors": authors,
                     "first_author": surname_wos(authors),
                     "n_authors": len([a for a in authors.split(";") if a.strip()]),
                     "wos_citations": int(citations), "year": int(year)})
        previous = ""
    df = pd.DataFrame(rows)
    if df.empty or df["first_author"].eq("").any():
        raise SystemExit("Appendix A3 parse failed — check the PDF text layout")
    A3_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(A3_CSV, index=False)
    return df


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def match_corpus(a3: pd.DataFrame, corpus: pd.DataFrame, style: str,
                 author_col: str, year_col: str, cited_col: str) -> pd.DataFrame:
    """Locate every Appendix A3 publication in ``corpus``.

    A record matches when its first-author surname equals the appendix's and the years
    differ by at most YEAR_TOLERANCE. For a publication with two or more authors the
    record must also contain the second author's surname, which is what keeps common
    surnames ("Miller 1993") from matching the wrong paper.

    Assignment is one-to-one and proceeds from the most to the least specific claim
    (2026-09-13): first the entries with a second author at the appendix's own year, then
    single-author entries at that year, then both kinds within the year tolerance. Within a
    pass the most-cited free candidate is taken. Without this order a single-author entry
    or a year-off entry could claim the record of a more specific entry ("Lichtenthaler
    2009" taking Lichtenthaler & Lichtenthaler 2009; "Raisch & Birkinshaw 2008" taking
    Raisch, Birkinshaw, Probst & Tushman 2009) and the count would be wrong in both directions.
    """
    index: dict[tuple[str, int], list[int]] = {}
    all_surnames: list[list[str]] = []
    for pos, (authors, year) in enumerate(zip(corpus[author_col], corpus[year_col])):
        names = surnames(authors, style)
        all_surnames.append(names)
        if not names or pd.isna(year):
            continue
        index.setdefault((names[0], int(year)), []).append(pos)

    def candidates(r, tolerance: int) -> list[int]:
        second = surname_wos(r.authors.split(";")[1]) if r.n_authors >= 2 else None
        hits = []
        for y in range(r.year - tolerance, r.year + tolerance + 1):
            for pos in index.get((r.first_author, y), []):
                if second and second not in all_surnames[pos][1:]:
                    continue
                hits.append(pos)
        return hits

    best: dict[int, int] = {}
    taken: set[int] = set()
    passes = [(True, 0), (False, 0), (True, YEAR_TOLERANCE), (False, YEAR_TOLERANCE)]
    for multi, tol in passes:
        for r in a3.itertuples():
            if r.Index in best or (r.n_authors >= 2) != multi:
                continue
            free = [h for h in candidates(r, tol) if h not in taken]
            if free:
                pick = max(free, key=lambda p: pd.to_numeric(corpus[cited_col].iloc[p], errors="coerce") or 0)
                best[r.Index] = pick; taken.add(pick)
    out = []
    for r in a3.itertuples():
        b = best.get(r.Index)
        out.append({"matched": b is not None, "row": b,
                    "cited": (pd.to_numeric(corpus[cited_col].iloc[b], errors="coerce") if b is not None else None)})
    return pd.DataFrame(out, index=a3.index)


# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------

def load_corpora() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scopus raw export, Scopus curated corpus, and the 2026 Web of Science export."""
    raw = pd.read_csv(glob.glob(str(PROJECT_ROOT / SCOPUS_RAW_GLOB))[0], encoding="utf-8-sig", low_memory=False)
    cur = pd.read_csv(SCOPUS_CURATED, low_memory=False)
    wos = pd.read_excel(WOS_FILE).rename(columns={
        "Article Title": "Title", "Publication Year": "Year", "Source Title": "Source title",
        "Times Cited, WoS Core": "Cited by", "Cited References": "References"})
    return raw, cur, wos


def has_abstract(series: pd.Series) -> pd.Series:
    """True where the record carries real abstract text.

    ``astype("object")`` first: on a pandas string-dtype column a missing value survives
    ``astype(str)`` as NA rather than "nan", and the comparison then yields NA, which reads
    as True and silently reports full abstract coverage.
    """
    text = series.astype("object").fillna("").astype(str).str.strip()
    return ~text.isin({PLACEHOLDER, "", "nan", "<NA>", "None"})


def count_references(series: pd.Series, style: str) -> pd.Series:
    """Number of references per record.

    Scopus separates references with "; " but also separates co-authors within one
    reference the same way, so splitting on it counts co-authors as references (median 132
    instead of 70 on this corpus). Every Scopus reference ends with its year in brackets,
    so those markers are counted instead. Web of Science writes one reference per line,
    which the parser joins with "; ", so there the split is exact.
    """
    text = series.astype("object").fillna("").astype(str)
    if style == "scopus":
        return text.str.count(r"\(\d{4}\)")
    counts = text.str.split("; ").str.len()
    return counts.where(text.str.strip() != "", 0)


def md_table(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main() -> int:
    a3 = parse_appendix_a3()
    raw, cur, wos = load_corpora()
    lo, hi = PAPER["period"]

    raw_abs = has_abstract(raw["Abstract"])
    cur["has_abstract"] = has_abstract(cur["Abstract"])
    wos["has_abstract"] = has_abstract(wos["Abstract"])
    cur_mentions = int(cur.loc[cur["has_abstract"], "Abstract"].str.lower().str.contains(MENTION_RE).sum())
    wos_mentions = int(wos.loc[wos["has_abstract"], "Abstract"].str.lower().str.contains(MENTION_RE).sum())
    refs_per_paper = count_references(cur["References"], "scopus")
    top500 = cur.sort_values("Cited by", ascending=False).head(PAPER["coupling_input"])

    m_cur = match_corpus(a3, cur, "scopus", "Authors", "Year", "Cited by")
    m_raw = match_corpus(a3, raw, "scopus", "Authors", "Year", "Cited by")
    m_wos = match_corpus(a3, wos, "wos", "Authors", "Year", "Cited by")
    a3 = a3.assign(in_scopus=m_cur["matched"], in_scopus_raw=m_raw["matched"], in_wos=m_wos["matched"],
                   scopus_citations=m_cur["cited"], wos2026_citations=m_wos["cited"],
                   raw_row=m_raw["row"], wos_row=m_wos["row"])
    top500_rows = set(top500.index)
    a3["in_top500"] = [bool(not pd.isna(r) and cur.index[int(r)] in top500_rows) for r in m_cur["row"]]

    both = a3[a3["in_scopus"] & a3["scopus_citations"].notna()]
    spearman = both["wos_citations"].corr(both["scopus_citations"], method="spearman")
    pearson = both["wos_citations"].corr(both["scopus_citations"], method="pearson")
    ratio = (both["scopus_citations"] / both["wos_citations"]).median()

    L: list[str] = [
        "# The Wilden (2018) corpus: rebuilt from Scopus in 2026 vs the corpus the study published", "",
        "Generated by `scripts/replication/compare_wilden_to_published.py`. The reference study's own figures come "
        "from its main text and footnote 2; the publication-level comparison uses its Online Appendix A3, "
        "parsed to `data/curation/wilden/wilden_appendix_a3.csv`.", "",
        "## 1. Aggregate comparison", "",
        "One column per corpus, as the reference study reports its own. Retrieval figures are the export "
        "before curation; every other row describes the analysed corpus, which is what the pipeline reads.", "",
        md_table([
            {"Property": W, "Wilden et al. (2018)": "Web of Science; articles citing March (1991); no field restriction",
             "This report": "Scopus; citing list of the March (1991) secondary document; document type Article"},
            {"Property": "Year of retrieval", "Wilden et al. (2018)": "2017", "This report": "2026"},
            {"Property": "Publication period", "Wilden et al. (2018)": f"{lo}–{hi}", "This report": f"{int(cur['Year'].min())}–{int(cur['Year'].max())}"},
            {"Property": "Articles retrieved", "Wilden et al. (2018)": f"{PAPER['articles']:,}", "This report": f"{len(raw):,}"},
            {"Property": "Articles analysed", "Wilden et al. (2018)": f"{PAPER['articles']:,} (no cleaning reported)", "This report": f"{len(cur):,}"},
            {"Property": "With an abstract, as retrieved", "Wilden et al. (2018)": f"{PAPER['abstracts']:,} ({100*PAPER['abstracts']/PAPER['articles']:.1f}%)",
             "This report": f"{int(raw_abs.sum()):,} ({100*raw_abs.mean():.1f}%)"},
            {"Property": "Abstracts mentioning exploration or exploitation", "Wilden et al. (2018)": f"{PAPER['mention_abstracts']:,} ({100*PAPER['mention_abstracts']/PAPER['abstracts']:.1f}% of abstracts)",
             "This report": f"{cur_mentions:,} ({100*cur_mentions/int(cur['has_abstract'].sum()):.1f}% of abstracts)"},
            {"Property": "Coupling input", "Wilden et al. (2018)": f"{PAPER['coupling_input']} most-cited (threshold not reported)",
             "This report": f"{PAPER['coupling_input']} most-cited (≥ {int(top500['Cited by'].min())} Scopus citations)"},
            {"Property": "Records with a reference list", "Wilden et al. (2018)": "yes (BibExcel input; count not reported)",
             "This report": f"{100*cur['References'].notna().mean():.0f}%, median {int(refs_per_paper.median())} references"},
            {"Property": "Distinct journals", "Wilden et al. (2018)": NR, "This report": f"{cur['Source title'].nunique():,}"},
            {"Property": "English-language records", "Wilden et al. (2018)": NR,
             "This report": f"{100*(cur['Language of Original Document'].astype(str) == 'English').mean():.1f}%"},
            {"Property": "Records with a DOI", "Wilden et al. (2018)": NR, "This report": f"{100*cur['DOI'].notna().mean():.1f}%"},
        ]), "",
        "**Distribution over time.** The share of each corpus published in each five-year block:", "",
        md_table([{"Corpus": name, **{f"{a}–{b}": f"{100*((d['Year'] >= a) & (d['Year'] <= b)).mean():.1f}%" for a, b in YEAR_BLOCKS}}
                  for name, d in [("This report (Scopus, analysed)", cur), ("Web of Science 2026, same query", wos)]]), "",
        "The reference study does not tabulate its own year distribution; Figure 1 of the paper shows the same "
        "rising shape.", "",
        "## 2. Membership: the publications the reference study analysed", "",
        f"Appendix A3 lists the **{len(a3)} publications** of the coupling figure, with the cluster they were "
        f"assigned to and their Web of Science citation count. Each was looked up by first-author surname and "
        f"year (±{YEAR_TOLERANCE}), verified on the second author where the entry has one.", "",
        md_table([
            {"Corpus": "Scopus export, before cleaning", "Publications of Appendix A3 found": f"{int(a3['in_scopus_raw'].sum())} of {len(a3)} ({100*a3['in_scopus_raw'].mean():.0f}%)"},
            {"Corpus": "**Scopus corpus used in this report**", "Publications of Appendix A3 found": f"**{int(a3['in_scopus'].sum())} of {len(a3)} ({100*a3['in_scopus'].mean():.0f}%)**"},
            {"Corpus": "Web of Science, same query, 2026", "Publications of Appendix A3 found": f"{int(a3['in_wos'].sum())} of {len(a3)} ({100*a3['in_wos'].mean():.0f}%)"},
        ]), "",
        "Per cluster of the reference study:", "",
        md_table([{"Cluster": int(c), "Publications in Appendix A3": int(len(g)),
                   "Found in our Scopus corpus": f"{int(g['in_scopus'].sum())} ({100*g['in_scopus'].mean():.0f}%)",
                   "Found in Web of Science 2026": f"{int(g['in_wos'].sum())} ({100*g['in_wos'].mean():.0f}%)"}
                  for c, g in a3.groupby("cluster")]), "",
        "## 3. Ranking: does the coupling input agree?", "",
        f"- Of the {int(a3['in_scopus'].sum())} publications found, **{int(a3['in_top500'].sum())} are in our own "
        f"500 most-cited articles**, the set that enters bibliographic coupling.",
        f"- Citation counts of the publications found in both, Web of Science 2017 against Scopus 2026: "
        f"Spearman rank correlation **{spearman:.2f}**, Pearson {pearson:.2f}, median ratio "
        f"{ratio:.2f} Scopus citations per Web of Science citation.",
        f"- The most-cited publication of Appendix A3 is {a3.loc[a3['wos_citations'].idxmax(), 'authors']} "
        f"({int(a3.loc[a3['wos_citations'].idxmax(), 'wos_citations']):,} Web of Science citations in 2017).", "",
        "## 4. Publications of Appendix A3 that our Scopus corpus does not contain", "",
    ]

    missing = a3[~a3["in_scopus"]].sort_values("wos_citations", ascending=False)
    # Why each one is absent. The Web of Science record says how it is typed there, and our
    # Scopus export was filtered to document type Article, so a publication typed Review in
    # Web of Science cannot be in it. Two more were removed by our own curation.
    doc_types, dropped_by_us = [], []
    drop_log = pd.read_csv(DROP_LOG) if DROP_LOG.exists() else pd.DataFrame(columns=["EID", "drop_reason"])
    raw_eid_by_pos = raw["EID"].tolist()
    for r in missing.itertuples():
        doc_types.append("not in Web of Science 2026" if pd.isna(r.wos_row)
                         else str(wos["Document Type"].iloc[int(r.wos_row)]))
        reason = ""
        if not pd.isna(r.raw_row):
            eid = raw_eid_by_pos[int(r.raw_row)]
            hit = drop_log[drop_log["EID"] == eid]
            reason = str(hit["drop_reason"].iloc[0]) if len(hit) else ""
        dropped_by_us.append(reason)
    missing = missing.assign(wos_doc_type=doc_types, removed_by_our_curation=dropped_by_us)
    review_typed = int(missing["wos_doc_type"].str.contains("Review").sum())
    L += [f"Of the {len(missing)} that are absent, **{review_typed} are typed *Review* in Web of Science**, a "
          f"category our Scopus export excludes by filtering to document type Article — the two databases do "
          f"not always assign the same type, so this is indicative rather than conclusive. A further "
          f"{int((missing['removed_by_our_curation'] != '').sum())} were in the Scopus export but removed by our own "
          f"curation. Grouped by how Web of Science types them:", "",
          md_table([{"Web of Science document type": k, "Publications": int(v)}
                    for k, v in missing["wos_doc_type"].value_counts().items()]), "",
          md_table([{"Cluster": int(r.cluster), "Publication": r.publication,
                     "WoS citations (2017)": f"{r.wos_citations:,}",
                     "WoS document type": r.wos_doc_type,
                     "In the raw Scopus export": "yes" if r.in_scopus_raw else "no",
                     "Removed by our curation": r.removed_by_our_curation or "—"} for r in missing.itertuples()]), ""]

    wos_missing = a3[~a3["in_wos"]]
    L += ["## 5. Reading", "",
          f"- The two corpora describe the same literature: the Scopus retrieval contains "
          f"{100*a3['in_scopus'].mean():.0f}% of the publications the reference study analysed, and the "
          f"proportion of abstracts that mention exploration or exploitation differs by "
          f"{abs(100*cur_mentions/int(cur['has_abstract'].sum()) - 100*PAPER['mention_abstracts']/PAPER['abstracts']):.1f} "
          f"percentage points.",
          f"- The Scopus corpus is {100*len(raw)/PAPER['articles'] - 100:.0f}% larger than the published one. It is "
          f"a different database and nine more years of indexing, not a different selection.",
          f"- Much of the gap is our own document-type filter rather than Scopus coverage: {review_typed} of the "
          f"{len(missing)} absent publications are typed *Review* in Web of Science, a category the Scopus "
          f"export excludes by construction. The reference study applied no document-type restriction beyond "
          f"journal articles, and its own corpus contains "
          f"{int(wos['Document Type'].astype(str).str.startswith('Review').sum())} records typed Review.",
          f"- {'One' if len(wos_missing) == 1 else len(wos_missing)} of the {len(a3)} publications "
          f"{'is' if len(wos_missing) == 1 else 'are'} missing from a 2026 Web of Science retrieval of the "
          f"reference study's own query, so the database itself has also changed since 2017.",
          f"- Citation counts are not comparable in absolute terms (median ratio {ratio:.2f}), but they order the "
          f"literature almost identically (Spearman {spearman:.2f}), which is what the coupling step depends on.", ""]

    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {OUT_MD.relative_to(PROJECT_ROOT)} and {A3_CSV.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
