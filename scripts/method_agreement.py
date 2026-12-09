"""Do the theme-extraction methods agree? Pairwise partition agreement for one run.

Reads ``all_methods_papers.csv`` of a run — one row per paper with the community or topic
each method assigned — and reports, for every pair of methods, the Adjusted Mutual Information
(AMI) and Adjusted Rand Index (ARI) between the two assignments, computed on the papers both
methods assigned (BERTopic outliers are excluded from its pairs). Both indices are
chance-corrected: 0 is what two unrelated partitions score, 1 is identity, and neither depends
on the number of groups, so a 5-community partition can be compared with a 13-topic one
(Vinh, Epps & Bailey, 2010).

Also written: the cross-tabulation of the two headline partitions (co-occurrence communities
against NMF topics, and against BERTopic topics) as row-percentages, which is what a reader
needs to see *how* the methods carve the corpus differently, not only how much.

Outputs, under the run directory:
  method_agreement.csv    one row per method pair: n_papers, AMI, ARI
  method_agreement.md     the same as a table, plus the two cross-tabulations

Usage: python scripts/method_agreement.py --run-id 0db38048f9aa
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "co-occurrence": "cooc_community",
    "NMF": "nmf_topic_id",
    "LDA": "lda_topic_id",
    "LSA": "lsa_topic_id",
    "BERTopic": "bertopic_topic_id",
}


def assignments(df: pd.DataFrame, method: str) -> pd.Series:
    """The method's assignment per paper, with unassigned papers (NaN, BERTopic outliers) dropped."""
    col = METHODS[method]
    s = df[col].where(df[col].notna() & (df[col].astype(str).str.strip() != ""))
    if method == "BERTopic":
        s = s.where(~df["bertopic_is_outlier"].astype(str).str.lower().isin({"true", "1"}))
        s = s.where(pd.to_numeric(s, errors="coerce") >= 0)
    s = s.dropna()
    # Co-occurrence communities are named, topics are numbered: factorise so both are integer codes.
    return pd.Series(pd.factorize(s.astype(str))[0], index=s.index)


def crosstab_pct(df: pd.DataFrame, row_method: str, col_method: str) -> pd.DataFrame:
    """Row-percentage cross-tabulation of two assignments on the papers both assigned."""
    a, b = assignments(df, row_method), assignments(df, col_method)
    idx = a.index.intersection(b.index)
    ct = pd.crosstab(a.loc[idx], b.loc[idx])
    return (100 * ct.div(ct.sum(axis=1), axis=0)).round(0).astype(int)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    run_dir = PROJECT_ROOT / "data" / "outputs" / args.run_id
    df = pd.read_csv(run_dir / "all_methods_papers.csv", low_memory=False)

    rows = []
    for m1, m2 in itertools.combinations(METHODS, 2):
        a, b = assignments(df, m1), assignments(df, m2)
        idx = a.index.intersection(b.index)
        rows.append({"method_a": m1, "method_b": m2, "n_papers": len(idx),
                     "groups_a": int(a.loc[idx].nunique()), "groups_b": int(b.loc[idx].nunique()),
                     "AMI": round(float(adjusted_mutual_info_score(a.loc[idx], b.loc[idx])), 3),
                     "ARI": round(float(adjusted_rand_score(a.loc[idx], b.loc[idx])), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "method_agreement.csv", index=False)

    lines = [f"# Method agreement — run {args.run_id}", "",
             f"Papers: {len(df):,}. AMI and ARI are chance-corrected (0 = unrelated partitions, 1 = identical) "
             "and independent of the number of groups. BERTopic outliers are excluded from its pairs.", "",
             "| Method A | Method B | Papers | Groups A | Groups B | AMI | ARI |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.method_a} | {r.method_b} | {r.n_papers:,} | {r.groups_a} | {r.groups_b} | {r.AMI:.3f} | {r.ARI:.3f} |"
              for r in out.itertuples()]
    for row_m, col_m in (("co-occurrence", "NMF"), ("co-occurrence", "BERTopic"), ("NMF", "BERTopic")):
        ct = crosstab_pct(df, row_m, col_m)
        lines += ["", f"## {row_m} (rows) against {col_m} (columns), row percentages", "",
                  "| " + row_m + " \\ " + col_m + " | " + " | ".join(str(c) for c in ct.columns) + " |",
                  "|---|" + "---|" * len(ct.columns)]
        lines += ["| " + str(i) + " | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(ct.index, ct.values)]
    (run_dir / "method_agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:5 + len(out)]))
    print(f"\nwrote {run_dir.relative_to(PROJECT_ROOT)}/method_agreement.{{csv,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
