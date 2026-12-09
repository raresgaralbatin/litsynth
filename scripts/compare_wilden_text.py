"""Compare the text-mining results on the Wilden corpus with what the reference study published.

The reference study (Wilden, Hohberger, Devinney & Lavie, 2018) reports its text mining in
four places: Table 1 (the Leximancer key concepts of each of the five coupling clusters, with
the share of the cluster's papers in which each concept occurs), Appendix A5 (the central
themes per year with their connectivity relative to the most central theme), Figures 3a/3b
(the yearly frequency of the terms exploration, exploitation and ambidexterity) and
Figures 4a/4b (dictionary-defined related concepts over time). This script produces the
counterpart of each from one run of the pipeline on the Wilden corpus and writes the
comparison tables the report's Chapter 9 quotes.

  cluster_key_concepts.{csv,md}   Table 1 concepts: their share vs. ours on the recovered
                                  Appendix A3 papers, and our own top concepts per cluster
  cluster_recovery.{csv,md}       agreement between the five coupling clusters and each text
                                  partition on the recovered papers (AMI, ARI, modal purity)
  themes_by_period.{csv,md}       A5 themes vs. our concept document shares, per period
  term_frequency.{csv}            exploration / exploitation / ambidexterity per year
  dictionary_neighbours.md        the study's exploration/exploitation dictionaries against
                                  the PPMI neighbours of the two terms in each window
  a3_matches.csv                  the recovered Appendix A3 papers with every assignment

Figures (docs/report/figures/ch9/): fig_9_1_term_frequency.{png,svg}

Usage:
    python scripts/compare_wilden_text.py --run-id f8c3cb7fbe18
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from scripts._common import resolve_run_id  # noqa: E402

APPENDIX_PDF = PROJECT_ROOT / "docs" / "reference" / "wilden_2018_appendix.pdf"
A3_CSV = PROJECT_ROOT / "data" / "curation" / "wilden_appendix_a3.csv"
PERIODS = [(1991, 2000), (2001, 2010), (2011, 2016)]     # Wilden et al. (2018), Appendix A4

CLUSTER_NAMES = {
    1: "Evolution, adaptation & organizational learning",
    2: "International learning & collaboration",
    3: "Dynamic capabilities & knowledge management",
    4: "Ambidexterity & performance",
    5: "Technology & innovation",
}
# Table 1 of the reference study: key concepts (Leximancer) per cluster with the share of the
# cluster's papers containing the concept. Transcribed from the published table.
TABLE1_CONCEPTS = {
    1: [("learning", 51), ("strategy", 36), ("performance", 35), ("change", 35), ("product", 34),
        ("processes", 26), ("marketing", 26), ("innovation", 23), ("competitive", 22), ("experience", 22)],
    2: [("alliance", 69), ("acquisition", 35), ("entry", 29), ("knowledge", 28), ("market", 26),
        ("relationships", 24), ("partner", 24), ("joint", 24), ("endowment", 22), ("experience", 21)],
    3: [("knowledge", 90), ("process", 58), ("capabilities", 56), ("product", 48), ("learning", 46),
        ("dynamic", 42), ("resources", 40), ("innovation", 36), ("change", 36), ("technological", 32)],
    4: [("exploitation", 87), ("exploration", 73), ("knowledge", 53), ("innovation", 42), ("performance", 33),
        ("structure", 33), ("learning", 28), ("processes", 27), ("strategic", 26), ("ambidexterity", 26)],
    5: [("technological", 66), ("knowledge", 65), ("patents", 58), ("innovation", 58), ("networks", 49),
        ("effect", 40), ("search", 31), ("organization", 24), ("industry", 23), ("exploration", 22)],
}
# Leximancer concept → the lemma our token stream carries for it.
LEMMA = {"processes": "process", "capabilities": "capability", "resources": "resource",
         "patents": "patent", "networks": "network", "relationships": "relationship"}
# Footnote 3 of the reference study: the dictionaries behind Figures 4a and 4b.
DICTIONARY = {
    "exploration": ["search", "variation", "risk_taking", "experimentation", "play", "flexibility",
                    "discovery", "innovation"],
    "exploitation": ["refinement", "choice", "production", "efficiency", "selection", "implementation",
                     "execution"],
}
TERMS_FIG3 = ["exploration", "exploitation", "ambidexterity"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def contains(tokens: list[str], concept: str) -> bool:
    """True if the concept is a token or a component of an underscore-joined token."""
    lemma = LEMMA.get(concept, concept)
    for t in tokens:
        if t == lemma or (("_" in t) and lemma in t.split("_")):
            return True
    return False


def parse_a5(pdf: Path) -> pd.DataFrame:
    """Appendix A5 → rows (year, theme, connectivity_pct), parsed from the layout text."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Online Appendix A5"))
    rows, year_pos, cols = [], [], []
    for line in lines[start + 1:]:
        if line.startswith("Note:"):
            break
        if re.search(r"\b(19|20)\d\d\b", line) and "Theme" not in line and "%" not in line:
            year_pos = [(int(m.group(1)), m.start()) for m in re.finditer(r"\b((?:19|20)\d\d)\b", line)]
            continue
        if "Theme" in line and "Connect." in line:
            # A "Theme" column belongs to the year whose header sits nearest above it; a year
            # without data ("insufficient data") has no column of its own.
            cols = [(m.start(), min(year_pos, key=lambda yp: abs(yp[1] - m.start()))[0])
                    for m in re.finditer(r"Theme", line)]
            continue
        if not year_pos or not cols:
            continue
        for k, (c0, year) in enumerate(cols):
            c1 = cols[k + 1][0] if k + 1 < len(cols) else len(line)
            cell = line[c0:c1].strip() if c0 < len(line) else ""
            m = re.match(r"([A-Za-z&\-]+)\s+(\d+)%", cell)
            if m:
                rows.append({"year": year, "theme": m.group(1), "connectivity": int(m.group(2))})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dataset", default="wilden_scopus")
    ap.add_argument("--fig-out", type=Path, default=PROJECT_ROOT / "docs" / "report" / "figures" / "ch9")
    args = ap.parse_args()

    from sklearn.metrics import adjusted_mutual_info_score as ami, adjusted_rand_score as ari
    from src.ingestion.base import ProcessedCorpus

    run_id, settings, _ = resolve_run_id(args.dataset)
    run_id = args.run_id or run_id
    run = PROJECT_ROOT / "data" / "outputs" / run_id
    out = run / "wilden_comparison"
    out.mkdir(exist_ok=True)
    corpus = ProcessedCorpus.load(run_id, PROJECT_ROOT / settings.paths.data_processed)
    tokens = {p.uid: corpus.tokenized_docs[p.uid] for p in corpus.papers if p.uid in corpus.tokenized_docs}
    years = {p.uid: p.year for p in corpus.papers}
    am = pd.read_csv(run / "all_methods_papers.csv", low_memory=False)
    vocab = set(pd.read_csv(run / "cooccurrence" / "community_membership.csv")["concept"].tolist())

    # ---- A3 papers matched into this corpus, with every assignment ----------------------
    spec = importlib.util.spec_from_file_location("cw", PROJECT_ROOT / "scripts" / "compare_wilden_to_published.py")
    cw = importlib.util.module_from_spec(spec); spec.loader.exec_module(cw)
    a3 = pd.read_csv(A3_CSV)
    ids = pd.read_csv(run / f"{args.dataset}_curated_with_ids.csv", low_memory=False)
    m = cw.match_corpus(a3, ids, "scopus", "Authors", "Year", "Cited by")
    a3["paper_id"] = [ids["paper_id"].iloc[int(r)] if pd.notna(r) else np.nan for r in m["row"]]
    matched = a3.dropna(subset=["paper_id"]).merge(am, on="paper_id", how="left")
    matched.to_csv(out / "a3_matches.csv", index=False)
    n_matched = len(matched)

    # ---- Table 1 key concepts: their share vs ours, and our own top concepts ------------
    # A concept cannot be measured when the corpus's own global stop list removes it.
    stop_words = {l.strip() for l in (PROJECT_ROOT / settings.paths.stopwords).read_text(encoding="utf-8").splitlines()
                  if l.strip() and not l.startswith("#")}
    rows, ours_top = [], []
    for c in sorted(CLUSTER_NAMES):
        sub = matched[matched.cluster == c]
        uids = sub["uid"].tolist()
        n = len(uids)
        for concept, pct in TABLE1_CONCEPTS[c]:
            lemma = LEMMA.get(concept, concept)
            stop = lemma in stop_words                    # removed by this corpus's global stop list
            share = np.nan if stop else 100 * sum(contains(tokens[u], concept) for u in uids) / n
            rows.append({"cluster": c, "concept": concept, "reference_pct": pct,
                         "our_pct": None if stop else round(share), "papers": n,
                         "note": "stop word for this corpus" if stop else ""})
        # our own top concepts on the same papers, from the co-occurrence vocabulary
        df_c = Counter()
        for u in uids:
            for t in set(tokens[u]):
                if t in vocab:
                    df_c[t] += 1
        top = [(t, round(100 * k / n)) for t, k in df_c.most_common(8)]
        ours_top.append({"cluster": c, "papers": n, "top_concepts": ", ".join(f"{t} ({p}%)" for t, p in top)})
    kc = pd.DataFrame(rows)
    kc.to_csv(out / "cluster_key_concepts.csv", index=False)
    ot = pd.DataFrame(ours_top)
    L = [f"# Table 1 key concepts against this pipeline — run `{run_id}`", "",
         f"{n_matched} of {len(a3)} Appendix A3 publications are in the corpus. For each cluster, the reference "
         "study's key concepts with the share of the cluster's papers containing them (Table 1), and the share "
         "of the recovered papers whose token stream contains the same concept (as a token or as a component "
         "of a joined phrase).", ""]
    for c in sorted(CLUSTER_NAMES):
        sub = kc[kc.cluster == c]
        L += [f"## Cluster {c}: {CLUSTER_NAMES[c]} ({int(sub.papers.iloc[0])} of "
              f"{int((a3.cluster == c).sum())} papers recovered)", "",
              md_table(sub[["concept", "reference_pct", "our_pct", "note"]]), "",
              "Our top concepts on the same papers: " + ot[ot.cluster == c].top_concepts.iloc[0], ""]
    # Spearman between their share and ours, over all measurable concepts
    meas = kc.dropna(subset=["our_pct"])
    rho = meas[["reference_pct", "our_pct"]].astype(float).corr(method="spearman").iloc[0, 1]
    diff = (meas.our_pct.astype(float) - meas.reference_pct).abs()
    L += [f"Over the {len(meas)} measurable concept–cluster pairs: Spearman rho = {rho:.2f} between the two "
          f"shares; median absolute difference {diff.median():.0f} points; ours higher in "
          f"{int((meas.our_pct.astype(float) > meas.reference_pct).sum())} pairs.", ""]
    (out / "cluster_key_concepts.md").write_text("\n".join(L), encoding="utf-8")

    # ---- Cluster recovery by the text partitions ---------------------------------------
    rec = []
    for label, col in [("co-occurrence", "cooc_community"), ("NMF", "nmf_topic_label"),
                       ("LDA", "lda_topic_label"), ("LSA", "lsa_topic_label"), ("BERTopic", "bertopic_topic_label")]:
        sub = matched[matched[col].notna()]
        if col.startswith("bertopic"):
            sub = sub[sub.bertopic_topic_id != -1]
        ct = pd.crosstab(sub.cluster, sub[col])
        purity = (ct.max(axis=1) / ct.sum(axis=1))
        rec.append({"method": label, "papers": len(sub), "groups": int(sub[col].nunique()),
                    "AMI": round(ami(sub.cluster, sub[col]), 3), "ARI": round(ari(sub.cluster, sub[col]), 3),
                    **{f"purity_c{c}": round(100 * purity.get(c, np.nan)) for c in sorted(CLUSTER_NAMES)},
                    **{f"modal_c{c}": (ct.loc[c].idxmax() if c in ct.index else "") for c in sorted(CLUSTER_NAMES)}})
    rec = pd.DataFrame(rec)
    rec.to_csv(out / "cluster_recovery.csv", index=False)
    L = [f"# Recovery of the five coupling clusters by the text partitions — run `{run_id}`", "",
         f"On the {n_matched} recovered Appendix A3 papers. Purity = share of a cluster's papers in the group "
         "that holds most of them.", "",
         md_table(rec[["method", "papers", "groups", "AMI", "ARI"] + [f"purity_c{c}" for c in sorted(CLUSTER_NAMES)]]), "",
         "Modal group per cluster:", ""]
    for r in rec.itertuples():
        L.append(f"- **{r.method}**: " + "; ".join(f"C{c} → {getattr(r, f'modal_c{c}')}" for c in sorted(CLUSTER_NAMES)))
    (out / "cluster_recovery.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- Themes by period: A5 vs our concept document shares -----------------------------
    a5 = parse_a5(APPENDIX_PDF)
    a5.to_csv(out / "a5_parsed.csv", index=False)
    per = []
    for a, b in PERIODS:
        uids = [u for u, y in years.items() if y and a <= y <= b and u in tokens]
        df_c = Counter()
        for u in uids:
            for t in set(tokens[u]):
                if t in vocab:
                    df_c[t] += 1
        top = df_c.most_common(10)
        mx = top[0][1] if top else 1
        ours = ", ".join(f"{t} ({100 * k / len(uids):.0f}%, {100 * k / mx:.0f})" for t, k in top)
        sub = a5[(a5.year >= a) & (a5.year <= b)]
        n_years = sub.year.nunique()
        agg = (sub.groupby("theme").agg(years=("year", "nunique"), mean_conn=("connectivity", "mean"))
                  .sort_values(["years", "mean_conn"], ascending=False))
        theirs = ", ".join(f"{t} ({int(r.years)}/{n_years} y, {r.mean_conn:.0f})" for t, r in agg.head(10).iterrows())
        per.append({"period": f"{a}–{b}", "papers": len(uids), "a5_years": n_years,
                    "reference_themes": theirs, "our_concepts": ours})
    per = pd.DataFrame(per)
    per.to_csv(out / "themes_by_period.csv", index=False)
    L = [f"# Central themes per period: Appendix A5 against this pipeline — run `{run_id}`", "",
         "Reference: themes of Appendix A5 aggregated over the years of the period — (years in which the theme "
         "is listed / years with data, mean connectivity relative to the year's most central theme). Ours: "
         "the concepts of the 200-concept vocabulary with the highest document share in the period — "
         "(share of the period's papers containing the concept, share relative to the top concept).", "",
         md_table(per)]
    (out / "themes_by_period.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- Figures 3a/3b: term frequency per year ------------------------------------------
    tf_rows = []
    by_year = defaultdict(list)
    for u, y in years.items():
        if y and u in tokens:
            by_year[y].append(u)
    for y in sorted(by_year):
        row = {"year": y, "papers": len(by_year[y])}
        for term in TERMS_FIG3:
            k = sum(contains(tokens[u], term) for u in by_year[y])
            row[term] = k
            row[f"{term}_pct"] = round(100 * k / len(by_year[y]), 1)
        tf_rows.append(row)
    tf = pd.DataFrame(tf_rows)
    tf.to_csv(out / "term_frequency.csv", index=False)
    _fig_term_frequency(tf, args.fig_out)

    # ---- Figures 4a/4b: dictionaries against the measured neighbourhoods ------------------
    nb = pd.read_csv(run / "diachronic" / "neighbors_by_year.csv")
    L = [f"# The study's exploration/exploitation dictionaries against the PPMI neighbourhoods — run `{run_id}`", ""]
    for term, words in DICTIONARY.items():
        L += [f"## {term}", "", f"Dictionary (footnote 3 of the reference study): {', '.join(words)}", ""]
        in_vocab = [w for w in words if w in vocab]
        L.append(f"In the 200-concept vocabulary: {', '.join(in_vocab) if in_vocab else 'none'}.")
        for w, g in nb[nb.term == term].groupby("window_start"):
            top = g.sort_values("rank").neighbor.tolist()
            hits = [x for x in top if x in words or any(x == LEMMA.get(d, d) for d in words)]
            L.append(f"- window from {w}: neighbours {', '.join(top[:10])} — dictionary hits: "
                     f"{', '.join(hits) if hits else 'none'}")
        L.append("")
    (out / "dictionary_neighbours.md").write_text("\n".join(L), encoding="utf-8")

    print(f"wrote {out.relative_to(PROJECT_ROOT)}/ ({n_matched} A3 papers recovered)")
    print(open(out / "cluster_recovery.md").read())
    print(open(out / "themes_by_period.md").read())
    return 0


def _fig_term_frequency(tf: pd.DataFrame, fig_out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["STIXGeneral", "DejaVu Serif", "Times New Roman"]
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    colours = ["#0072B2", "#E69F00", "#009E73"]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for ax, kind, ylabel in [(axes[0], "", "papers containing the term"),
                             (axes[1], "_pct", "share of the year's papers (%)")]:
        # the share is not shown for years with fewer than twenty papers (1991–1995)
        d = tf if kind == "" else tf[tf.papers >= 20]
        for term, col in zip(TERMS_FIG3, colours):
            ax.plot(d.year, d[f"{term}{kind}"], color=col, lw=1.8, label=term)
        ax.set_xlabel("year"); ax.set_ylabel(ylabel, fontsize=8.5)
        ax.tick_params(labelsize=8); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig_out.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out / "fig_9_1_term_frequency.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_out / "fig_9_1_term_frequency.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
