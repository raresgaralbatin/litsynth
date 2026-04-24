"""Generate human-readable paper→topic CSVs joining doc_topics with title/authors.

For every run in data/outputs/, writes:
  - papers_index.csv                — uid, title, year, authors, doi
  - classical/{lda,nmf,lsa}_papers.csv  — uid, title, year, topic_id, topic_label, topic_prob
  - bertopic/papers.csv             — uid, title, year, topic_id, topic_label, topic_probability, is_outlier
  - cooccurrence/papers.csv         — uid, title, year, primary_community, primary_community_id,
                                      n_concepts_in_primary, total_concepts_matched
                                      (concept-based assignment: a paper's primary community is the
                                       one to which the largest share of its tokens belongs)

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
    "flow":   "acb63d619148",
    "wilden": "c458b5e77c57",
}


def _load_papers(run_id: str) -> pd.DataFrame:
    p = project_root / "data" / "processed" / f"papers_{run_id}.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_parquet(p)
    def _join_authors(val):
        if val is None:
            return ""
        try:
            items = list(val)
        except TypeError:
            return str(val)
        return "; ".join(str(x) for x in items)
    df["authors"] = df["authors"].apply(_join_authors)
    return df[["uid", "title", "year", "authors", "doi"]]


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
        merged[cols].sort_values(["topic_id", "topic_prob"], ascending=[True, False]).to_csv(
            out_path, index=False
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
    merged[cols].sort_values(["topic_id", "topic_probability"], ascending=[True, False]).to_csv(
        out_path, index=False
    )
    print(f"  wrote {out_path.relative_to(project_root)} ({len(merged)} rows)")


def _save_cooccurrence_papers(
    papers: pd.DataFrame, cooccurrence_dir: Path, run_id: str
) -> None:
    """Derive a primary community per paper from token-membership.

    Track A clusters CONCEPTS, not papers. We compute a primary community per
    paper as the community to which the largest number of that paper's tokens
    belong. Reported alongside the raw concept-match count for transparency —
    a paper may legitimately span multiple communities.
    """
    summary_path = cooccurrence_dir / "community_summary.json"
    gexf_path = cooccurrence_dir / "concept_network.gexf"
    tokenized_path = (
        project_root / "data" / "processed" / f"tokenized_{run_id}.json"
    )
    if not (summary_path.exists() and gexf_path.exists() and tokenized_path.exists()):
        print(
            f"  [skip cooccurrence] missing one of: "
            f"{summary_path.name}, {gexf_path.name}, {tokenized_path.name}"
        )
        return

    import networkx as nx
    g = nx.read_gexf(str(gexf_path))

    # Re-run Louvain at the same seed used in src/text_mining/cooccurrence.py
    # (random_state=42, weight="pmi_score") to recover the concept→community
    # partition, then map each community ID to its summary name by largest
    # weighted-degree node — same convention as ConceptClustering.
    import community as community_louvain  # python-louvain
    partition = community_louvain.best_partition(
        g, weight="pmi_score", random_state=42
    )
    community_ids = sorted(set(partition.values()))
    community_names: dict[int, str] = {}
    for cid in community_ids:
        members = [n for n, c in partition.items() if c == cid]
        sub = g.subgraph(members)
        wd = dict(sub.degree(weight="pmi_score"))
        community_names[cid] = (
            max(wd, key=wd.__getitem__) if wd else f"c{cid}"
        )
    concept_to_community = partition

    tokenized = json.loads(tokenized_path.read_text())

    rows = []
    for uid, tokens in tokenized.items():
        comm_counts: Counter[int] = Counter()
        for tok in tokens:
            cid = concept_to_community.get(tok)
            if cid is not None:
                comm_counts[cid] += 1
        if not comm_counts:
            primary_id = None
            primary_name = ""
            n_in_primary = 0
            total_matched = 0
        else:
            primary_id, n_in_primary = comm_counts.most_common(1)[0]
            primary_name = community_names.get(primary_id, f"c{primary_id}")
            total_matched = sum(comm_counts.values())
        rows.append({
            "uid": uid,
            "primary_community": primary_name,
            "primary_community_id": primary_id,
            "n_concepts_in_primary": n_in_primary,
            "total_concepts_matched": total_matched,
        })

    df = pd.DataFrame(rows)
    merged = df.merge(papers, on="uid", how="left")
    cols = [
        "uid", "title", "authors", "year",
        "primary_community", "primary_community_id",
        "n_concepts_in_primary", "total_concepts_matched",
    ]
    out_path = cooccurrence_dir / "papers.csv"
    merged[cols].sort_values(
        ["primary_community", "n_concepts_in_primary"], ascending=[True, False]
    ).to_csv(out_path, index=False)
    print(f"  wrote {out_path.relative_to(project_root)} ({len(merged)} rows)")


def process_run(run_id: str) -> None:
    out_base = project_root / "data" / "outputs" / run_id
    if not out_base.exists():
        raise SystemExit(f"No run at {out_base}")
    print(f"\n[{run_id}]")
    papers = _load_papers(run_id)
    _save_papers_index(papers, out_base)
    classical_dir = out_base / "classical"
    if classical_dir.exists():
        _save_classical_papers(papers, classical_dir)
    bertopic_dir = out_base / "bertopic"
    if bertopic_dir.exists():
        _save_bertopic_papers(papers, bertopic_dir)
    cooccurrence_dir = out_base / "cooccurrence"
    if cooccurrence_dir.exists():
        _save_cooccurrence_papers(papers, cooccurrence_dir, run_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--run-id", help="Explicit run_id (overrides --dataset)")
    parser.add_argument("--all", action="store_true",
                        help="Process all known dataset presets")
    args = parser.parse_args()

    if args.all:
        for ds in sorted(DATASET_PRESETS.keys()):
            process_run(DATASET_PRESETS[ds])
    elif args.run_id:
        process_run(args.run_id)
    elif args.dataset:
        process_run(DATASET_PRESETS[args.dataset])
    else:
        parser.error("Provide --dataset, --run-id, or --all")


if __name__ == "__main__":
    main()
