"""Static figures for the text-mining chapter (Chapter 8), drawn from one run's artefacts.

Every figure reads the run directory only, so the figures regenerate from the same
files the chapter's numbers come from. Interactive HTML versions of most of them already
exist under the run directory; these are the print versions for the report.

  fig_8_1_concept_network     concept co-occurrence network, nodes coloured by community
  fig_8_2_coherence_grid      c_v against K for NMF, LDA and LSA (mean of the grid seeds, min–max band)
  fig_8_3_bertopic_map        documents in the two-dimensional UMAP projection, coloured by topic
  fig_8_4_connectivity        share of each year's papers touching each community (heat map)
  fig_8_5_topics_over_time    share of each BERTopic topic per time window (heat map)
  fig_8_6_drift_flow          PPMI neighbourhood of `flow` in each drift window (ring panels)
  fig_8_A_drift_terms         the same for the other four drift terms (appendix)

Usage: python scripts/report_figures_ch8.py --run-id 0db38048f9aa [--out docs/report/figures/ch8]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INK = "#111111"
MUTED = "#6e6e6e"
# Okabe–Ito: colour-blind safe, fixed order, never cycled beyond eight series.
CATEGORICAL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#999999"]
SEQUENTIAL = "Blues"

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["STIXGeneral", "DejaVu Serif", "Times New Roman"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {stem}.png / .svg")


def short_topic_label(label_auto: str, n_words: int = 2) -> str:
    """'3_game_gamification_games_gamified' → 'game, gamification'."""
    parts = label_auto.split("_")[1:]
    return ", ".join(parts[:n_words])


# ---------------------------------------------------------------------------

def fig_concept_network(run: Path, out: Path) -> None:
    g = nx.read_gexf(run / "cooccurrence" / "concept_network.gexf")
    mem = pd.read_csv(run / "cooccurrence" / "community_membership.csv")
    community = dict(zip(mem["concept"], mem["community_id"]))
    names = dict(zip(mem["community_id"], mem["community_name"]))
    order = sorted(names, key=lambda c: -(mem["community_id"] == c).sum())
    colour = {c: CATEGORICAL[i] for i, c in enumerate(order)}

    wdeg = dict(g.degree(weight="pmi_score"))
    pos = nx.spring_layout(g, weight="pmi_score", seed=42, k=0.35, iterations=200)
    fig, ax = plt.subplots(figsize=(9, 8))
    # Edges: only the strongest quarter, faintly, so the layout reads without clutter.
    weights = np.array([d["pmi_score"] for _, _, d in g.edges(data=True)])
    cut = np.quantile(weights, 0.75)
    for u, v, d in g.edges(data=True):
        if d["pmi_score"] >= cut:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#bbbbbb", lw=0.35, alpha=0.5, zorder=1)
    for c in order:
        nodes = [n for n in g if community.get(n) == c]
        ax.scatter([pos[n][0] for n in nodes], [pos[n][1] for n in nodes],
                   s=[14 + 2.2 * wdeg[n] for n in nodes], color=colour[c], edgecolor="white",
                   linewidth=0.5, zorder=3, label=f"{names[c]} ({len(nodes)} concepts)")
        # label the four most connected concepts of each community
        for n in sorted(nodes, key=lambda x: -wdeg[x])[:4]:
            ax.annotate(n, pos[n], fontsize=7.5, color=INK, ha="center", va="bottom",
                        xytext=(0, 4), textcoords="offset points", zorder=4)
    ax.set_axis_off()
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False,
              title="Community (Leiden, medoid partition)", title_fontsize=8.5)
    save(fig, out, "fig_8_1_concept_network")


def fig_coherence_grid(run: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for i, m in enumerate(("nmf", "lda", "lsa")):
        d = pd.read_csv(run / "classical" / f"coherence_grid_{m}.csv")
        g = d.groupby("n_topics")["coherence"].agg(["mean", "min", "max"]).reset_index()
        ax.fill_between(g["n_topics"], g["min"], g["max"], color=CATEGORICAL[i], alpha=0.15, lw=0)
        ax.plot(g["n_topics"], g["mean"], color=CATEGORICAL[i], lw=1.8, marker="o", ms=3.2)
        best = g.loc[g["mean"].idxmax()]
        ax.annotate(f"{m.upper()}  (K = {int(best['n_topics'])}, c$_v$ = {best['mean']:.3f})",
                    (g["n_topics"].iloc[-1], g["mean"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8.5, color=CATEGORICAL[i], va="center")
    ax.axvline(7, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel("Number of topics K")
    ax.set_ylabel("Topic coherence c$_v$")
    ax.set_xticks(range(5, 21))
    ax.set_xlim(4.5, 24.5)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    save(fig, out, "fig_8_2_coherence_grid")


def fig_bertopic_map(run: Path, out: Path) -> None:
    xy = np.load(run / "bertopic" / "embeddings_2d.npy")
    dt = pd.read_parquet(run / "bertopic" / "doc_topics.parquet")
    tk = json.load(open(run / "bertopic" / "topic_keywords.json"))
    sizes = {int(k): v["size"] for k, v in tk.items() if int(k) >= 0}
    labels = {int(k): short_topic_label(v["label_auto"]) for k, v in tk.items() if int(k) >= 0}
    top = sorted(sizes, key=lambda t: -sizes[t])[:8]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    rest = ~dt["topic_id"].isin(top)
    ax.scatter(xy[rest.values, 0], xy[rest.values, 1], s=6, color="#c8c8c8", lw=0, label="other topics", zorder=1)
    for i, t in enumerate(top):
        m = (dt["topic_id"] == t).values
        ax.scatter(xy[m, 0], xy[m, 1], s=7, color=CATEGORICAL[i], lw=0, zorder=2,
                   label=f"{t}: {labels[t]} ({sizes[t]})")
        cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
        ax.annotate(f"{t} {labels[t]}", (cx, cy), fontsize=8, color=INK, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75), zorder=3)
    ax.set_axis_off()
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5, frameon=False, title="Topic (eight largest)", title_fontsize=8)
    save(fig, out, "fig_8_3_bertopic_map")


def _heatmap(ax, mat: np.ndarray, rows: list[str], cols: list[str], vmax: float, fmt: str, cbar_label: str):
    im = ax.imshow(mat, cmap=SEQUENTIAL, aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7.5, rotation=90 if len(cols) > 14 else 0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    if mat.size <= 400:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.8,
                        color="white" if v > 0.6 * vmax else INK)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar_label, fontsize=8); cb.ax.tick_params(labelsize=7)


def fig_topics_over_time(run: Path, out: Path) -> None:
    tot = pd.read_csv(run / "temporal" / "dynamic_bertopic" / "topics_over_time.csv")
    tk = json.load(open(run / "bertopic" / "topic_keywords.json"))
    sizes = {int(k): v["size"] for k, v in tk.items() if int(k) >= 0}
    labels = {int(k): f"{k} {short_topic_label(v['label_auto'])}" for k, v in tk.items() if int(k) >= 0}
    tot = tot[tot["Topic"] >= 0]
    piv = tot.pivot_table(index="Topic", columns="Timestamp", values="Frequency", aggfunc="sum").fillna(0)
    share = 100 * piv.div(piv.sum(axis=0), axis=1)
    share = share.loc[sorted(share.index, key=lambda t: -sizes[t])]
    manifest = json.load(open(run / "temporal" / "dynamic_bertopic" / "manifest.json"))
    windows = {a: f"{a}–{b}" for a, b in manifest.get("windows", [])}
    cols = [windows.get(int(round(c)), f"{int(round(c))}") for c in share.columns]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    _heatmap(ax, share.values, [labels[t] for t in share.index], cols, vmax=float(share.values.max()), fmt="{:.0f}",
             cbar_label="share of the window's documents (%)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.set_xlabel("time window")
    save(fig, out, "fig_8_5_topics_over_time")


def fig_connectivity(run: Path, out: Path) -> None:
    ct = pd.read_parquet(run / "cooccurrence" / "connectivity_table.parquet")
    papers = pd.read_csv(run / "papers_index.csv", low_memory=False)
    n_by_year = papers["year"].value_counts()
    comms = [c for c in ct.columns if c != "year"]
    years = ct["year"].astype(int).tolist()
    mat = ct[comms].values.T.astype(float)
    cols = [f"{y}{'*' if n_by_year.get(y, 0) < 5 else ''}" for y in years]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    _heatmap(ax, mat, comms, cols, vmax=100, fmt="{:.0f}", cbar_label="share of the year's papers (%)")
    ax.set_xlabel("year (* fewer than five papers)")
    save(fig, out, "fig_8_4_connectivity")


def _wrap(name: str, limit: int = 13) -> str:
    """Break a long underscore-joined concept at the underscore nearest its middle."""
    if len(name) <= limit or "_" not in name:
        return name
    cuts = [i for i, ch in enumerate(name) if ch == "_"]
    cut = min(cuts, key=lambda i: abs(i - len(name) / 2))
    return name[:cut + 1] + "\n" + name[cut + 1:]


def _ring_panel(ax, neighbours: list[tuple[str, float]], persistent: set[str], title: str, pmi_max: float) -> None:
    """One drift window: the term at the centre, its neighbours on a ring, line width for PPMI."""
    n = len(neighbours)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.15, 2.15); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8, pad=1)
    for i, (name, pmi) in enumerate(neighbours):
        ang = np.pi / 2 - 2 * np.pi * i / n                     # start at twelve o'clock, clockwise
        x, y = np.cos(ang), np.sin(ang)
        colour = CATEGORICAL[0] if name in persistent else MUTED
        ax.plot([0, x], [0, y], color=colour, lw=0.6 + 2.6 * pmi / pmi_max, solid_capstyle="round",
                alpha=0.9, zorder=1)
        ax.scatter([x], [y], s=16, color=colour, zorder=3, linewidths=0)
        lx, ly = 1.2 * x, 1.2 * y
        ha = "center" if abs(x) < 0.25 else ("left" if x > 0 else "right")
        va = "center" if abs(y) < 0.25 else ("bottom" if y > 0 else "top")
        ax.text(lx, ly, f"{_wrap(name)}\n{pmi:.1f}", fontsize=6.3, ha=ha, va=va, color=INK, linespacing=1.0)
    ax.scatter([0], [0], s=60, color=INK, zorder=4, linewidths=0)


def _drift_figure(run: Path, out: Path, terms: list[str], stem: str, top_k: int = 8) -> None:
    nb = pd.read_csv(run / "diachronic" / "neighbors_by_year.csv")
    summ = pd.read_csv(run / "diachronic" / "drift_summary.csv")
    windows = sorted(nb["window_start"].unique())
    fig, axes = plt.subplots(len(terms), len(windows), figsize=(2.6 * len(windows), 2.5 * len(terms)),
                             squeeze=False)
    for r, term in enumerate(terms):
        sub = nb[(nb["term"] == term) & (nb["rank"] <= top_k)]
        counts = sub.groupby("neighbor")["window_start"].nunique()
        persistent = set(counts[counts >= 2].index)              # in the top list of two or more windows
        pmi_max = float(sub["pmi"].max())
        for c, w in enumerate(windows):
            g = sub[sub["window_start"] == w].sort_values("rank")
            row = summ[(summ["term"] == term) & (summ["window_start"] == w)].iloc[0]
            title = f"{term}   {int(row.window_start)}–{int(row.window_end) - 1}   ({int(row.term_df)} papers)"
            ax = axes[r, c]
            if g.empty or row.term_df < 5:
                ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.15, 2.15); ax.set_aspect("equal"); ax.axis("off")
                ax.set_title(title, fontsize=8, pad=1)
                ax.text(0, 0, "fewer than five papers", fontsize=7, ha="center", va="center", color=MUTED)
                continue
            _ring_panel(ax, list(zip(g["neighbor"], g["pmi"])), persistent, title, pmi_max)
    fig.subplots_adjust(wspace=0.08, hspace=0.1)
    save(fig, out, stem)


def fig_drift_flow(run: Path, out: Path) -> None:
    _drift_figure(run, out, ["flow"], "fig_8_6_drift_flow")


def fig_drift_terms(run: Path, out: Path) -> None:
    _drift_figure(run, out, ["flow_experience", "enjoyment", "immersion", "materialism"], "fig_8_A_drift_terms")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "report" / "figures" / "ch8")
    args = ap.parse_args()
    run = PROJECT_ROOT / "data" / "outputs" / args.run_id
    for f in (fig_concept_network, fig_coherence_grid, fig_bertopic_map, fig_connectivity, fig_topics_over_time,
              fig_drift_flow, fig_drift_terms):
        f(run, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
