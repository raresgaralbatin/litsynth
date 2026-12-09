"""Generate human-readable paper→topic CSVs and the cross-method comparison table.

Per-run outputs written to data/outputs/{run_id}/:
  papers_index.csv
      uid, title, year, authors, doi — a plain catalogue of the corpus.

  cooccurrence/papers.csv
      uid, title, authors, year, primary_community, n_concepts_in_primary,
      total_concepts_matched.  Primary community = the community of the
      reported partition (cooccurrence/community_membership.csv) to which the
      largest share of a paper's filtered tokens belong.  Concept-level
      assignment; see docs/outputs.md for caveats.

  classical/{lsa,lda,nmf}_papers.csv
      uid, title, authors, year, topic_id, topic_label, topic_prob.
      Sorted by topic_id asc, then topic_prob desc so the most representative
      paper for each topic appears at the top of its block.

  bertopic/papers.csv
      uid, title, authors, year, topic_id, topic_label_{auto,llm},
      topic_probability, is_outlier.  All papers, including those that had no
      abstract (embedded on title alone).

  all_methods_papers.{csv,xlsx}
      One row per paper, one column group per method — the cross-method
      comparison table.  Sorted by lda_topic_id so papers in the same LDA
      topic cluster together; open in Excel and sort/filter freely.
      Columns:
        uid, title, authors, year, doi
        cooc_community, cooc_strength_pct   (co-occurrence primary community)
        lda_topic_id, lda_topic_label, lda_topic_prob
        nmf_topic_id, nmf_topic_label, nmf_topic_prob
        lsa_topic_id, lsa_topic_label, lsa_topic_prob
        bertopic_topic_id, bertopic_topic_label,
        bertopic_topic_prob, bertopic_is_outlier

Called by the pipeline after the topic tracks (stage 6), or on its own via
``litsynth index DATASET``. With ``ids_from`` (the curated corpus CSV) every table
gains the shared ``paper_id`` column; see ``litsynth.ingestion.paper_ids``.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from litsynth.ingestion.paper_ids import PAPER_ID_COLUMN, number_papers, sidecar_path
from litsynth.paths import DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT

log = logging.getLogger(__name__)


def _rel(path: Path) -> Path:
    """Path relative to the project root when inside it, for short log lines."""
    try:
        return path.relative_to(PROJECT_ROOT)
    except ValueError:
        return path


# Column widths (chars) for the Excel sheet.
_EXCEL_COL_WIDTHS: dict[str, int] = {
    "paper_id":               9,
    "uid":                   34,
    "title":                 58,
    "authors":               38,
    "year":                   6,
    "doi":                   32,
    "cooc_community":        26,
    "cooc_strength_pct":     12,
    "lda_topic_id":           6,
    "lda_topic_label":       34,
    "lda_topic_prob":         8,
    "nmf_topic_id":           6,
    "nmf_topic_label":       34,
    "nmf_topic_prob":         8,
    "lsa_topic_id":           6,
    "lsa_topic_label":       34,
    "lsa_topic_prob":         8,
    "bertopic_topic_id":      6,
    "bertopic_topic_label":  34,
    "bertopic_topic_prob":    8,
    "bertopic_is_outlier":   10,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_papers(run_id: str, processed_dir: Path) -> pd.DataFrame:
    """Load the canonical Paper parquet and flatten authors to a semicolon string."""
    p = processed_dir / f"papers_{run_id}.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_parquet(p)

    def _join(val: object) -> str:
        if val is None:
            return ""
        try:
            return "; ".join(str(x) for x in val)
        except TypeError:
            return str(val)

    df["authors"] = df["authors"].apply(_join)
    return df[["uid", "title", "year", "authors", "doi"]]


def _norm_title(s: object) -> str:
    """Lowercase alphanumeric-only title key for fallback matching."""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _assign_paper_ids(
    papers: pd.DataFrame, raw_csv: Path, out_base: Path
) -> pd.DataFrame:
    """Add a `paper_id` column = 1-based row number in the canonical raw CSV.

    The supervisor cross-references paper #N between this pipeline's outputs
    and the teammate's bibliometric outputs; both sides share the SAME
    citation-ranked CSV, so the row number is the ID contract. The raw CSV
    is never modified (that would change the run_id hash) — instead a
    sidecar copy with the paper_id column is written to the run folder.

    Papers are matched by normalised DOI first, then normalised title.
    Raw rows dropped at ingestion (duplicates) keep their ID in the sidecar
    but have no output rows; that is expected and reported.
    """
    raw = number_papers(raw_csv)

    sidecar = sidecar_path(raw_csv, out_base)
    raw.to_csv(sidecar, index=False)
    log.info(f"  wrote {_rel(sidecar)} ({len(raw)} rows)")

    doi_col = "DOI" if "DOI" in raw.columns else "doi"
    title_col = "Title" if "Title" in raw.columns else "title"
    # key → ALL raw row ids with that key. The corpus contains near-duplicate
    # rows (case-differing DOIs, EID-record + DOI-record of the same paper)
    # that survive ingestion dedup, so a key can map to several rows. Each
    # raw id is consumed at most once (one-to-one), giving every output row
    # a distinct paper_id.
    doi_to_ids: dict[str, list[int]] = {}
    title_to_ids: dict[str, list[int]] = {}
    for pid, d, t in zip(raw[PAPER_ID_COLUMN], raw[doi_col], raw[title_col]):
        dk = str(d).strip().lower()
        if dk and dk != "nan":
            doi_to_ids.setdefault(dk, []).append(pid)
        tk = _norm_title(t)
        if tk:
            title_to_ids.setdefault(tk, []).append(pid)

    used: set[int] = set()

    def _take(candidates: list[int]) -> object:
        for pid in candidates:
            if pid not in used:
                used.add(pid)
                return pid
        return None

    def _lookup(row: pd.Series) -> object:
        dk = str(row["doi"]).strip().lower()
        if dk and dk != "nan":
            pid = _take(doi_to_ids.get(dk, []))
            if pid is not None:
                return pid
        return _take(title_to_ids.get(_norm_title(row["title"]), []))

    papers = papers.copy()
    papers.insert(0, "paper_id", papers.apply(_lookup, axis=1).astype("Int64"))
    n_missing = int(papers["paper_id"].isna().sum())
    log.info(
        f"  paper_id assigned: {len(papers) - n_missing}/{len(papers)} matched"
        + (f" — {n_missing} UNMATCHED (inspect manually!)" if n_missing else "")
    )
    return papers


def _write_excel(df: pd.DataFrame, path: Path) -> None:
    """Write df to an xlsx file with frozen header, autofilter, and set column widths."""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        log.info("  [skip xlsx] openpyxl not installed — only CSV written")
        return

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="all_methods")
        ws = writer.sheets["all_methods"]

        # Freeze the header row
        ws.freeze_panes = "A2"

        # Autofilter across all columns
        ws.auto_filter.ref = ws.dimensions

        # Column widths
        for col_idx, col_name in enumerate(df.columns, start=1):
            width = _EXCEL_COL_WIDTHS.get(col_name, 18)
            col_letter = openpyxl.utils.get_column_letter(col_idx)
            ws.column_dimensions[col_letter].width = width

        # Bold + light-grey fill on the header row
        from openpyxl.styles import Font, PatternFill
        header_fill = PatternFill("solid", fgColor="D9D9D9")
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill


# ---------------------------------------------------------------------------
# Per-track writers
# ---------------------------------------------------------------------------

def _save_papers_index(papers: pd.DataFrame, out_dir: Path) -> None:
    out_path = out_dir / "papers_index.csv"
    papers.to_csv(out_path, index=False)
    log.info(f"  wrote {_rel(out_path)} ({len(papers)} rows)")


def _save_classical_papers(papers: pd.DataFrame, classical_dir: Path) -> None:
    for method in ("lsa", "lda", "nmf"):
        dt_path = classical_dir / f"{method}_doc_topics.parquet"
        if not dt_path.exists():
            continue
        dt = pd.read_parquet(dt_path)
        id_cols = ["paper_id"] if "paper_id" in papers.columns else []
        merged = dt.merge(
            papers[id_cols + ["uid", "title", "authors"]], on="uid", how="left"
        )
        cols = id_cols + ["uid", "title", "authors", "year",
                          "topic_id", "topic_label", "topic_prob"]
        cols = [c for c in cols if c in merged.columns]
        out_path = classical_dir / f"{method}_papers.csv"
        (
            merged[cols]
            .sort_values(["topic_id", "topic_prob"], ascending=[True, False])
            .to_csv(out_path, index=False)
        )
        log.info(f"  wrote {_rel(out_path)} ({len(merged)} rows)")


def _save_bertopic_papers(papers: pd.DataFrame, bertopic_dir: Path) -> None:
    dt_path = bertopic_dir / "doc_topics.parquet"
    if not dt_path.exists():
        return
    dt = pd.read_parquet(dt_path)
    id_cols = ["paper_id"] if "paper_id" in papers.columns else []
    merged = dt.merge(
        papers[id_cols + ["uid", "title", "authors"]], on="uid", how="left"
    )
    cols = id_cols + [
        "uid", "title", "authors", "year",
        "topic_id", "topic_label_auto", "topic_label_llm",
        "topic_probability", "is_outlier",
    ]
    cols = [c for c in cols if c in merged.columns]
    out_path = bertopic_dir / "papers.csv"
    (
        merged[cols]
        .sort_values(["topic_id", "topic_probability"], ascending=[True, False])
        .to_csv(out_path, index=False)
    )
    log.info(f"  wrote {_rel(out_path)} ({len(merged)} rows)")


def _save_cooccurrence_papers(
    papers: pd.DataFrame, cooccurrence_dir: Path, run_id: str, processed_dir: Path
) -> None:
    """Derive a primary community per paper from token-membership.

    Track A clusters CONCEPTS, not papers.  Primary community = the community of
    the reported partition (cooccurrence/community_membership.csv) to which the
    largest number of a paper's filtered tokens belong.
    n_concepts_in_primary / total_concepts_matched is included so the
    strength of assignment can be judged.
    """
    summary_path = cooccurrence_dir / "community_summary.json"
    gexf_path    = cooccurrence_dir / "concept_network.gexf"
    tokenized_path = processed_dir / f"tokenized_{run_id}.json"
    if not (summary_path.exists() and gexf_path.exists() and tokenized_path.exists()):
        log.info(
            "  [skip cooccurrence/papers.csv] missing: "
            + ", ".join(
                p.name for p in (summary_path, gexf_path, tokenized_path)
                if not p.exists()
            )
        )
        return

    membership_path = cooccurrence_dir / "community_membership.csv"
    if membership_path.exists():
        # The reported partition, written by cooccurrence.save_outputs(). This is
        # the only correct source: the reported partition is the Leiden medoid
        # over seeded runs, which no re-run of a clustering call reproduces.
        mem = pd.read_csv(membership_path)
        partition: dict[str, int] = dict(zip(mem["concept"], mem["community_id"].astype(int)))
        community_names: dict[int, str] = dict(
            zip(mem["community_id"].astype(int), mem["community_name"])
        )
    else:
        # Legacy runs (before 2026-09-10) did not persist the partition. Re-running
        # Louvain here reproduces the *comparison* partition, not the reported
        # Leiden medoid, so the result is flagged loudly rather than silently used.
        import community as community_louvain  # python-louvain
        import networkx as nx

        log.info(
            "  [WARNING] cooccurrence/community_membership.csv missing — falling back to a "
            "Louvain re-run at seed 42, which is NOT the reported partition. Re-run the "
            "cooccurrence step of this run to regenerate the membership file."
        )
        g = nx.read_gexf(str(gexf_path))
        partition = community_louvain.best_partition(
            g, weight="pmi_score", random_state=42
        )
        community_names = {}
        for cid in sorted(set(partition.values())):
            members = [n for n, c in partition.items() if c == cid]
            wd = dict(g.subgraph(members).degree(weight="pmi_score"))
            community_names[cid] = max(wd, key=wd.__getitem__) if wd else f"c{cid}"

    tokenized: dict[str, list[str]] = json.loads(tokenized_path.read_text())

    rows = []
    for uid, tokens in tokenized.items():
        counts: Counter[int] = Counter(
            partition[tok] for tok in tokens if tok in partition
        )
        if counts:
            primary_id, n_primary = counts.most_common(1)[0]
            rows.append({
                "uid": uid,
                "primary_community":    community_names[primary_id],
                "primary_community_id": primary_id,
                "n_concepts_in_primary": n_primary,
                "total_concepts_matched": sum(counts.values()),
            })
        else:
            rows.append({
                "uid": uid,
                "primary_community":    None,
                "primary_community_id": None,
                "n_concepts_in_primary": 0,
                "total_concepts_matched": 0,
            })

    df = pd.DataFrame(rows).merge(papers, on="uid", how="left")
    id_cols = ["paper_id"] if "paper_id" in papers.columns else []
    cols = id_cols + [
        "uid", "title", "authors", "year",
        "primary_community", "primary_community_id",
        "n_concepts_in_primary", "total_concepts_matched",
    ]
    out_path = cooccurrence_dir / "papers.csv"
    (
        df[cols]
        .sort_values(["primary_community", "n_concepts_in_primary"], ascending=[True, False])
        .to_csv(out_path, index=False)
    )
    log.info(f"  wrote {_rel(out_path)} ({len(df)} rows)")


# ---------------------------------------------------------------------------
# Cross-method comparison table
# ---------------------------------------------------------------------------

def _build_combined_methods_table(papers: pd.DataFrame, out_base: Path) -> None:
    """Build all_methods_papers.{csv,xlsx} — one row per paper, one column group per method.

    Reads the already-generated per-method parquets and the cooccurrence
    papers.csv (written earlier in process_run).  Uses the papers spine so
    every paper appears even if a track is missing for that run.

    The Excel file includes a frozen header, autofilter, and set column widths
    so the supervisor can sort/filter directly in any spreadsheet application.
    """
    merged = papers.copy()

    # --- Co-occurrence (primary community + assignment strength) -----------
    cooc_path = out_base / "cooccurrence" / "papers.csv"
    if cooc_path.exists():
        cooc = pd.read_csv(
            cooc_path,
            usecols=["uid", "primary_community", "n_concepts_in_primary",
                     "total_concepts_matched"],
        )
        cooc["cooc_strength_pct"] = (
            (cooc["n_concepts_in_primary"]
             / cooc["total_concepts_matched"].replace(0, float("nan")))
            * 100
        ).round(1)
        cooc = cooc.rename(columns={"primary_community": "cooc_community"})[
            ["uid", "cooc_community", "cooc_strength_pct"]
        ]
        merged = merged.merge(cooc, on="uid", how="left")

    # --- Classical models (LDA, NMF, LSA) ---------------------------------
    for method in ("lda", "nmf", "lsa"):
        path = out_base / "classical" / f"{method}_doc_topics.parquet"
        if not path.exists():
            continue
        dt = pd.read_parquet(
            path, columns=["uid", "topic_id", "topic_label", "topic_prob"]
        ).rename(columns={
            "topic_id":    f"{method}_topic_id",
            "topic_label": f"{method}_topic_label",
            "topic_prob":  f"{method}_topic_prob",
        })
        merged = merged.merge(dt, on="uid", how="left")

    # --- BERTopic ----------------------------------------------------------
    bt_path = out_base / "bertopic" / "doc_topics.parquet"
    if bt_path.exists():
        bt = pd.read_parquet(bt_path)
        # Prefer the LLM label when it was generated; fall back to auto label.
        if "topic_label_llm" in bt.columns and "topic_label_auto" in bt.columns:
            bt["bertopic_topic_label"] = bt["topic_label_llm"].where(
                bt["topic_label_llm"].notna() & (bt["topic_label_llm"].astype(str) != ""),
                bt["topic_label_auto"],
            )
        elif "topic_label_auto" in bt.columns:
            bt["bertopic_topic_label"] = bt["topic_label_auto"]
        else:
            bt["bertopic_topic_label"] = ""

        bt = bt.rename(columns={
            "topic_id":          "bertopic_topic_id",
            "topic_probability": "bertopic_topic_prob",
            "is_outlier":        "bertopic_is_outlier",
        })[["uid", "bertopic_topic_id", "bertopic_topic_label",
            "bertopic_topic_prob", "bertopic_is_outlier"]]
        merged = merged.merge(bt, on="uid", how="left")

    # Sort by paper_id when present so the table's row order matches the
    # shared citation-ranked CSV (the supervisor's cross-reference contract).
    # Otherwise fall back to the historical LDA grouping.
    if "paper_id" in merged.columns:
        merged = merged.sort_values("paper_id", na_position="last")
    elif "lda_topic_id" in merged.columns:
        merged = merged.sort_values(
            ["lda_topic_id", "lda_topic_prob"], ascending=[True, False]
        )

    # Round probabilities to 4 dp for readability
    for col in merged.select_dtypes("float").columns:
        if col.endswith("_prob") or col.endswith("_pct"):
            merged[col] = merged[col].round(4)

    csv_path = out_base / "all_methods_papers.csv"
    merged.to_csv(csv_path, index=False)
    log.info(f"  wrote {_rel(csv_path)} ({len(merged)} rows, {len(merged.columns)} cols)")

    xlsx_path = out_base / "all_methods_papers.xlsx"
    _write_excel(merged, xlsx_path)
    log.info(f"  wrote {_rel(xlsx_path)}")


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

def build_paper_index(
    run_id: str,
    *,
    ids_from: Path | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
    processed_dir: Path = DATA_DIR / "processed",
) -> Path:
    """Write every per-method paper table and the cross-method table for one run."""
    out_base = outputs_dir / run_id
    if not out_base.exists():
        raise FileNotFoundError(f"No run at {out_base}")
    log.info("[%s] paper index", run_id)

    papers = _load_papers(run_id, processed_dir)
    if ids_from is not None:
        papers = _assign_paper_ids(papers, ids_from, out_base)
    _save_papers_index(papers, out_base)

    if (out_base / "classical").exists():
        _save_classical_papers(papers, out_base / "classical")

    if (out_base / "bertopic").exists():
        _save_bertopic_papers(papers, out_base / "bertopic")

    if (out_base / "cooccurrence").exists():
        _save_cooccurrence_papers(papers, out_base / "cooccurrence", run_id, processed_dir)

    # Cross-method table last — depends on all per-track files being present.
    _build_combined_methods_table(papers, out_base)
    return out_base
