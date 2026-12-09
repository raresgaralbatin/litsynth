"""Compare two pipeline runs — old (approved) vs new (after corpus/stop-list fixes).

Answers the question that has to be answered before a corrected run replaces
the supervisor-reviewed one: *did the topic structure move, and by how much?*

Reads only what is on disk under data/outputs/{run_id}/ for both runs and
writes one Markdown report. It never modifies either run.

Reported:
  1. Corpus  — documents in each run, shared documents (by uid), removed/added.
  2. BERTopic — K (topics), outlier count, per-topic sizes; on the SHARED
     documents: Adjusted Mutual Information (AMI) and Adjusted Rand Index
     (ARI) between the two topic assignments, plus a contingency crosswalk
     (each old topic → the new topic that absorbs most of its papers).
  3. Co-occurrence — communities, modularity, stability ARI, top concepts per
     community, side by side.
  4. NMF — selected K and best coherence from the grid.

Usage:
    python scripts/compare_runs.py --old fed396d79c96 --new <NEW_RUN_ID>
    python scripts/compare_runs.py --old fed396d79c96 --new <NEW_RUN_ID> --out path.md

AMI is the right agreement measure here because the two partitions may have
different numbers of clusters; ARI is reported alongside for readers used to
it. Both are chance-corrected (Hubert & Arabie 1985; Vinh, Epps & Bailey 2010).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _load_bertopic_papers(run_dir: Path) -> pd.DataFrame | None:
    p = run_dir / "bertopic" / "papers.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, low_memory=False)
    needed = {"uid", "topic_id"}
    if not needed.issubset(df.columns):
        return None
    return df


def _load_json(path: Path) -> dict | list | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _bertopic_section(old: pd.DataFrame | None, new: pd.DataFrame | None) -> list[str]:
    lines = ["## 2. BERTopic", ""]
    if old is None or new is None:
        lines.append("_bertopic/papers.csv missing for at least one run — skipped._")
        return lines

    def _k(df: pd.DataFrame) -> tuple[int, int]:
        topics = df["topic_id"].astype(int)
        return int(topics[topics >= 0].nunique()), int((topics == -1).sum())

    k_old, out_old = _k(old)
    k_new, out_new = _k(new)
    lines += [
        "| | old | new |",
        "|---|---|---|",
        f"| documents | {len(old)} | {len(new)} |",
        f"| topics (K) | {k_old} | {k_new} |",
        f"| outliers (topic −1) | {out_old} | {out_new} |",
        "",
    ]

    shared = old[["uid", "topic_id"]].merge(
        new[["uid", "topic_id"]], on="uid", suffixes=("_old", "_new")
    )
    lines.append(f"Shared documents (joined on `uid`): **{len(shared)}**  ")
    removed = set(old["uid"]) - set(new["uid"])
    added = set(new["uid"]) - set(old["uid"])
    lines.append(f"Removed in new run: {len(removed)} · Added in new run: {len(added)}")
    lines.append("")

    try:
        from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
        ami = adjusted_mutual_info_score(shared["topic_id_old"], shared["topic_id_new"])
        ari = adjusted_rand_score(shared["topic_id_old"], shared["topic_id_new"])
        lines += [
            "**Agreement on shared documents** (chance-corrected; 1.0 = identical partition):",
            "",
            f"- Adjusted Mutual Information: **{ami:.3f}**",
            f"- Adjusted Rand Index: **{ari:.3f}**",
            "",
        ]
        # non-outlier-only variant: outliers are a catch-all and depress agreement
        core = shared[(shared["topic_id_old"] >= 0) & (shared["topic_id_new"] >= 0)]
        if len(core):
            ami_c = adjusted_mutual_info_score(core["topic_id_old"], core["topic_id_new"])
            lines.append(
                f"- AMI excluding outliers on either side ({len(core)} docs): **{ami_c:.3f}**"
            )
            lines.append("")
    except ImportError:
        lines.append("_scikit-learn not importable — agreement scores skipped._")
        lines.append("")

    # crosswalk: for each old topic, where did its papers go?
    lines += ["**Crosswalk — each old topic → new topic absorbing most of its papers**", "",
              "| old topic | size (shared) | → new topic | share |", "|---|---|---|---|"]
    ct = pd.crosstab(shared["topic_id_old"], shared["topic_id_new"])
    for old_t, row in ct.iterrows():
        if row.sum() == 0:
            continue
        best = row.idxmax()
        lines.append(f"| {old_t} | {int(row.sum())} | {best} | {row.max() / row.sum():.0%} |")
    lines.append("")
    return lines


def _cooc_section(old_dir: Path, new_dir: Path) -> list[str]:
    lines = ["## 3. Co-occurrence (Track A)", ""]
    rows = []
    for label, d in (("old", old_dir), ("new", new_dir)):
        stab = _load_json(d / "cooccurrence" / "stability_summary.json") or {}
        summ = _load_json(d / "cooccurrence" / "community_summary.json") or []
        leiden = _load_json(d / "cooccurrence" / "leiden_comparison.json") or {}
        rows.append((label, stab, summ, leiden))
    lines += ["| | old | new |", "|---|---|---|"]
    def _g(stab, k, fmt="{:.3f}"):
        return fmt.format(stab[k]) if k in stab else "—"
    o, n = rows[0][1], rows[1][1]
    lines.append(f"| communities (main partition) | {len(rows[0][2]) or '—'} | {len(rows[1][2]) or '—'} |")
    lines.append(f"| communities, bootstrap mean ± sd | {_g(o,'n_communities_mean','{:.1f}')} ± {_g(o,'n_communities_std','{:.1f}')} | {_g(n,'n_communities_mean','{:.1f}')} ± {_g(n,'n_communities_std','{:.1f}')} |")
    lines.append(f"| modularity (mean) | {_g(o,'modularity_mean')} | {_g(n,'modularity_mean')} |")
    lines.append(f"| stability ARI to main | {_g(o,'mean_ari_to_main')} | {_g(n,'mean_ari_to_main')} |")
    lines.append(f"| intra-community cosine | {_g(o,'mean_intra_cosine_mean')} | {_g(n,'mean_intra_cosine_mean')} |")
    lo, ln = rows[0][3], rows[1][3]
    if lo or ln:
        def _f(d: dict, key: str, fmt: str = "{:.3f}") -> str:
            return fmt.format(d[key]) if key in d else "—"
        # Since 2026-09-08 the main partition may be Leiden with Louvain as the
        # comparison (cooccurrence.yaml::main_algorithm); label rows from the file.
        def _algo(d: dict, key: str, default: str) -> str:
            return str(d.get(key, default)).capitalize()
        main_o, main_n = _algo(lo, "main_algorithm", "louvain"), _algo(ln, "main_algorithm", "louvain")
        cmp_o, cmp_n = _algo(lo, "comparison_algorithm", "leiden"), _algo(ln, "comparison_algorithm", "leiden")
        lines.append(f"| main partition algorithm | {main_o} | {main_n} |")
        lines.append(f"| comparison partition: communities ({cmp_o} / {cmp_n}) | {_f(lo, 'n_communities', '{}')} | {_f(ln, 'n_communities', '{}')} |")
        lines.append(f"| comparison partition: modularity | {_f(lo, 'modularity')} | {_f(ln, 'modularity')} |")
        lines.append(f"| ARI main vs comparison | {_f(lo, 'ari_vs_main')} | {_f(ln, 'ari_vs_main')} |")
        lines.append(f"| main communities internally disconnected | {_f(lo, 'main_disconnected_communities', '{}')} | {_f(ln, 'main_disconnected_communities', '{}')} |")
    lines.append("")
    for label, _, summ, _ in rows:
        if not summ:
            continue
        lines += [f"**{label} — top concepts per community**", "", "| # | size | top concepts |", "|---|---|---|"]
        for c in sorted(summ, key=lambda x: -x.get("size", 0)):
            top = ", ".join(c.get("top_concepts", [])[:8])
            lines.append(f"| {c.get('id','?')} | {c.get('size','?')} | {top} |")
        lines.append("")
    return lines


def _nmf_section(old_dir: Path, new_dir: Path) -> list[str]:
    lines = ["## 4. NMF (Track C)", "", "| | old | new |", "|---|---|---|"]
    vals = []
    for d in (old_dir, new_dir):
        p = d / "classical" / "coherence_grid_nmf.csv"
        if not p.exists():
            vals.append(("—", "—"))
            continue
        g = pd.read_csv(p)
        agg = g.groupby("n_topics")["coherence"].mean()
        vals.append((int(agg.idxmax()), f"{agg.max():.3f}"))
    lines.append(f"| selected K | {vals[0][0]} | {vals[1][0]} |")
    lines.append(f"| best mean c_v | {vals[0][1]} | {vals[1][1]} |")
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, help="run_id of the approved/reference run")
    ap.add_argument("--new", required=True, help="run_id of the corrected run")
    ap.add_argument("--out", type=Path, default=None,
                    help="Markdown output (default: data/outputs/{new}/comparison_vs_{old}.md)")
    args = ap.parse_args()

    base = PROJECT_ROOT / "data" / "outputs"
    old_dir, new_dir = base / args.old, base / args.new
    for d in (old_dir, new_dir):
        if not d.is_dir():
            ap.error(f"run directory not found: {d}")

    old_bt, new_bt = _load_bertopic_papers(old_dir), _load_bertopic_papers(new_dir)

    lines = [f"# Run comparison — `{args.old}` (old) vs `{args.new}` (new)", "",
             "Generated by scripts/compare_runs.py. Nothing in either run was modified.", "",
             "## 1. Corpus", ""]
    if old_bt is not None and new_bt is not None:
        lines += [f"- old: {len(old_bt)} documents", f"- new: {len(new_bt)} documents",
                  f"- shared (by uid): {len(set(old_bt['uid']) & set(new_bt['uid']))}", ""]
    lines += _bertopic_section(old_bt, new_bt)
    lines += _cooc_section(old_dir, new_dir)
    lines += _nmf_section(old_dir, new_dir)
    lines += ["## 5. Reading the result", "",
              "- BERTopic K within ±3 of the old run and AMI on shared documents ≥ ~0.7 → the",
              "  structure is preserved; report the change in one sentence.",
              "- Larger movement → the corrected run is a different partition; report the",
              "  crosswalk above as a result rather than swapping runs silently.",
              "- Co-occurrence: expect modularity and stability to RISE after the stop-list",
              "  promotion (that was the effect in the clean_v3 variant).", ""]

    out = args.out or (new_dir / f"comparison_vs_{args.old}.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
