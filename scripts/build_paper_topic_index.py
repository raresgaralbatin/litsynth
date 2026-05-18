"""Generate human-readable paper→topic CSVs and the cross-method comparison table.

Per-run outputs written to data/outputs/{run_id}/:
  papers_index.csv
      uid, title, year, authors, doi — a plain catalogue of the corpus.

  cooccurrence/papers.csv
      uid, title, authors, year, primary_community, n_concepts_in_primary,
      total_concepts_matched.  Primary community = the Louvain community to
      which the largest share of a paper's filtered tokens belong.  Concept-
      level assignment; see OUTPUTS.md for caveats.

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

Usage:
    python scripts/build_paper_topic_index.py --dataset flow
    python scripts/build_paper_topic_index.py --dataset wilden
    python scripts/build_paper_topic_index.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


DATASET_PRESETS = {
    "flow":   ("config/base.yaml",        "data/raw/wos.xls",                       "config/sources/wos.yaml",    "wos"),
    "wilden": ("config/wilden_base.yaml", "data/raw/wilden_source_enhanced",         "config/sources/wos.yaml",    "wos"),
    "csikszentmihalyi": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv",
        "config/sources/scopus.yaml",
        "scopus",
    ),
}


def _resolve_run_id(dataset: str) -> str:
    """Compute the run_id for a dataset preset."""
    cfg, data, src_cfg_path, loader_type = DATASET_PRESETS[dataset]
    from src.config import get_settings, load_source_config
    settings = get_settings(project_root / cfg)
    src_cfg = load_source_config(project_root / src_cfg_path)
    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(src_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(src_cfg, settings)
    return loader.compute_run_id(
        project_root / data, project_root / src_cfg_path
    )

# Column widths (chars) for the Excel sheet.
_EXCEL_COL_WIDTHS: dict[str, int] = {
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

def _load_papers(run_id: str) -> pd.DataFrame:
    """Load the canonical Paper parquet and flatten authors to a semicolon string."""
    p = project_root / "data" / "processed" / f"papers_{run_id}.parquet"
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


def _write_excel(df: pd.DataFrame, path: Path) -> None:
    """Write df to an xlsx file with frozen header, autofilter, and set column widths."""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print(f"  [skip xlsx] openpyxl not installed — only CSV written")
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
    print(f"  wrote {out_path.relative_to(project_root)} ({len(papers)} rows)")


def _save_classical_papers(papers: pd.DataFrame, classical_dir: Path) -> None:
    for method in ("lsa", "lda", "nmf"):
        dt_path = classical_dir / f"{method}_doc_topics.parquet"
        if not dt_path.exists():
            continue
        dt = pd.read_parquet(dt_path)
        merged = dt.merge(papers[["uid", "title", "authors"]], on="uid", how="left")
        cols = ["uid", "title", "authors", "year", "topic_id", "topic_label", "topic_prob"]
        cols = [c for c in cols if c in merged.columns]
        out_path = classical_dir / f"{method}_papers.csv"
        (
            merged[cols]
            .sort_values(["topic_id", "topic_prob"], ascending=[True, False])
            .to_csv(out_path, index=False)
        )
        print(f"  wrote {out_path.relative_to(project_root)} ({len(merged)} rows)")


def _save_bertopic_papers(papers: pd.DataFrame, bertopic_dir: Path) -> None:
    dt_path = bertopic_dir / "doc_topics.parquet"
    if not dt_path.exists():
        return
    dt = pd.read_parquet(dt_path)
    merged = dt.merge(papers[["uid", "title", "authors"]], on="uid", how="left")
    cols = [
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
    print(f"  wrote {out_path.relative_to(project_root)} ({len(merged)} rows)")


def _save_cooccurrence_papers(
    papers: pd.DataFrame, cooccurrence_dir: Path, run_id: str
) -> None:
    """Derive a primary community per paper from token-membership.

    Track A clusters CONCEPTS, not papers.  Primary community = the Louvain
    community to which the largest number of a paper's filtered tokens belong.
    n_concepts_in_primary / total_concepts_matched is included so the
    strength of assignment can be judged.
    """
    summary_path = cooccurrence_dir / "community_summary.json"
    gexf_path    = cooccurrence_dir / "concept_network.gexf"
    tokenized_path = (
        project_root / "data" / "processed" / f"tokenized_{run_id}.json"
    )
    if not (summary_path.exists() and gexf_path.exists() and tokenized_path.exists()):
        print(
            f"  [skip cooccurrence/papers.csv] missing: "
            + ", ".join(
                p.name for p in (summary_path, gexf_path, tokenized_path)
                if not p.exists()
            )
        )
        return

    import networkx as nx
    import community as community_louvain  # python-louvain

    g = nx.read_gexf(str(gexf_path))

    # Re-run Louvain at the canonical seed so the partition matches what the
    # cooccurrence module uses (random_state=42, weight="pmi_score").
    partition = community_louvain.best_partition(
        g, weight="pmi_score", random_state=42
    )
    community_names: dict[int, str] = {}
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
    cols = [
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
    print(f"  wrote {out_path.relative_to(project_root)} ({len(df)} rows)")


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

    # Sort by LDA topic first (most interpretable grouping for manual review),
    # then by LDA probability desc so the most representative paper comes first.
    if "lda_topic_id" in merged.columns:
        merged = merged.sort_values(
            ["lda_topic_id", "lda_topic_prob"], ascending=[True, False]
        )

    # Round probabilities to 4 dp for readability
    for col in merged.select_dtypes("float").columns:
        if col.endswith("_prob") or col.endswith("_pct"):
            merged[col] = merged[col].round(4)

    csv_path = out_base / "all_methods_papers.csv"
    merged.to_csv(csv_path, index=False)
    print(f"  wrote {csv_path.relative_to(project_root)} ({len(merged)} rows, {len(merged.columns)} cols)")

    xlsx_path = out_base / "all_methods_papers.xlsx"
    _write_excel(merged, xlsx_path)
    print(f"  wrote {xlsx_path.relative_to(project_root)}")


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

def process_run(run_id: str) -> None:
    out_base = project_root / "data" / "outputs" / run_id
    if not out_base.exists():
        raise SystemExit(f"No run at {out_base}")
    print(f"\n[{run_id}]")

    papers = _load_papers(run_id)
    _save_papers_index(papers, out_base)

    if (out_base / "classical").exists():
        _save_classical_papers(papers, out_base / "classical")

    if (out_base / "bertopic").exists():
        _save_bertopic_papers(papers, out_base / "bertopic")

    if (out_base / "cooccurrence").exists():
        _save_cooccurrence_papers(papers, out_base / "cooccurrence", run_id)

    # Cross-method table last — depends on all per-track files being present.
    _build_combined_methods_table(papers, out_base)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build paper→topic index CSVs and the cross-method comparison "
            "table for one or all pipeline runs."
        )
    )
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--run-id", help="Explicit run_id (overrides --dataset)")
    parser.add_argument(
        "--all", action="store_true",
        help="Process all known dataset presets",
    )
    args = parser.parse_args()

    if args.all:
        for ds in sorted(DATASET_PRESETS.keys()):
            process_run(_resolve_run_id(ds))
    elif args.run_id:
        process_run(args.run_id)
    elif args.dataset:
        process_run(_resolve_run_id(args.dataset))
    else:
        parser.error("Provide --dataset, --run-id, or --all")


if __name__ == "__main__":
    main()
