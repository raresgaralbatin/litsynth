"""Draw the corpus-selection flow diagram (Chapter 4, Figure 4.1) in the PRISMA
2020 layout: phase labels on the left, one column of retained records, side
boxes for what left at each step and why. Every number is read from
data/curation/flow/curation_summary_{version}.json, so the figure regenerates when
the curation changes.

Usage:
    python scripts/figures/plot_curation_funnel.py                # v4 → docs/report/figures/
    python scripts/figures/plot_curation_funnel.py --version v4 --out docs/report/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from litsynth.paths import PROJECT_ROOT

INK = "#111111"
NUM = "#1a4fb8"        # counts in blue, as in PRISMA figures
PHASE_FILL = "#cfe2f3"
PHASE_EDGE = "#7fa7cc"
FRAME = "#6e6e6e"

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["STIXGeneral", "DejaVu Serif", "Times New Roman"]
plt.rcParams["mathtext.fontset"] = "stix"


def _box(ax, x, y, w, h, lines, size=10.5):
    """Plain rectangle with centred text; ``lines`` is a list of (text, is_number)
    segments per line, so counts can be coloured without mathtext."""
    ax.add_patch(Rectangle((x, y), w, h, linewidth=1.0, edgecolor=INK, facecolor="white"))
    # One centred text block per box; segments are joined so the layout is
    # exact (mixing colours inside a line needs renderer metrics — not worth it).
    text = "\n".join("".join(t for t, _ in segs) for segs in lines)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, linespacing=1.35)


def _plain(text):
    return [[(text, False)]]


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.0, color=INK, shrinkA=0, shrinkB=0))


def _phase(ax, y0, y1, label, x0=0.15, x1=10.6):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=0.9, edgecolor=FRAME,
                           facecolor="none", linestyle=(0, (4, 3))))
    ax.add_patch(FancyBboxPatch((x0 - 0.62, y0 + 0.15), 0.42, y1 - y0 - 0.3,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                linewidth=0.9, edgecolor=PHASE_EDGE, facecolor=PHASE_FILL))
    ax.text(x0 - 0.41, (y0 + y1) / 2, label, rotation=90, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=INK)


def draw(summary: dict, out_stem: Path) -> None:
    s = summary
    dr = s["drop_reasons_filters_1_2"]
    n_export, n_12 = s["n_input_papers"], s["n_pass_filters_1_2"]
    n_ph, n_rec, n_noabs = s["n_placeholder_abstract_scopus"], s["n_abstract_recovered"], s["n_removed_no_abstract"]
    n_3, n_dup, n_kept = s["n_pass_filter_3"], s["n_removed_near_duplicate"], s["n_kept"]
    kinds = s.get("near_duplicate_kinds", {})
    n_exact = kinds.get("identical_doi", 0) + kinds.get("doi_case_variant", 0)
    n_near = n_dup - n_exact

    fig, ax = plt.subplots(figsize=(8.6, 9.6))
    ax.set_xlim(-0.6, 10.8)
    ax.set_ylim(0, 13.2)
    ax.axis("off")

    # geometry
    lx, lw = 0.55, 4.6        # left column
    rx, rw = 5.85, 4.55       # right column
    cx = lx + lw / 2

    # --- Identification ---------------------------------------------------
    _phase(ax, 10.55, 12.95, "Identification")
    _box(ax, lx, 11.05, lw, 1.5, [
        [("Records identified from Scopus", False)],
        [("(reference search for the focal author)", False)],
        [("(n = ", False), (f"{n_export:,}", True), (")", False)]])

    # --- Curation ---------------------------------------------------------
    _phase(ax, 2.95, 10.3, "Curation")
    _box(ax, lx, 8.55, lw, 1.15, [
        [("Records checked against the two", False)],
        [("inclusion criteria (n = ", False), (f"{n_export:,}", True), (")", False)]])
    _box(ax, rx, 8.15, rw, 1.55, [
        [("Records excluded (n = ", False), (f"{n_export - n_12:,}", True), (")", False)],
        [("Journal not in the ranking lists (n = ", False), (f"{dr['journal_only']:,}", True), (")", False)],
        [("No citation of the focal author (n = ", False), (f"{dr['no_csik_citation_only']}", True), (")", False)],
        [("Both (n = ", False), (f"{dr['both_reasons']}", True), (")", False)]], size=9.6)

    _box(ax, lx, 6.35, lw, 1.15, [
        [("Records meeting both criteria", False)],
        [("(n = ", False), (f"{n_12:,}", True), (")", False)]])
    _box(ax, rx, 5.85, rw, 1.65, [
        [("Records without an abstract (n = ", False), (f"{n_ph}", True), (")", False)],
        [("Abstract retrieved from the publisher", False)],
        [("or another database (n = ", False), (f"{n_rec}", True), ("), kept", False)],
        [("No abstract exists (n = ", False), (f"{n_noabs}", True), ("), excluded", False)]], size=9.6)

    _box(ax, lx, 4.15, lw, 1.15, [
        [("Records with an abstract", False)],
        [("(n = ", False), (f"{n_3:,}", True), (")", False)]])
    _box(ax, rx, 3.55, rw, 1.65, [
        [("Duplicate records removed (n = ", False), (f"{n_dup}", True), (")", False)],
        [("Same DOI indexed twice (n = ", False), (f"{n_exact}", True), (")", False)],
        [("Same article under two DOIs, or", False)],
        [("with and without a DOI (n = ", False), (f"{n_near}", True), (")", False)]], size=9.6)

    # --- Included ---------------------------------------------------------
    _phase(ax, 0.55, 2.7, "Included", x1=5.6)
    _box(ax, lx, 1.0, lw, 1.3, [
        [("Articles included in the analysis", False)],
        [("(n = ", False), (f"{n_kept:,}", True), (")", False)]])

    # arrows down the column
    for y_top, y_bot in [(11.05, 9.7), (8.55, 7.5), (6.35, 5.3), (4.15, 2.3)]:
        _arrow(ax, cx, y_top, cx, y_bot)
    # arrows to the side boxes (from the middle of the main box they explain)
    for y_main, y_side in [(8.55 + 1.15 / 2, 8.15 + 1.55 / 2), (6.35 + 1.15 / 2, 5.85 + 1.65 / 2),
                           (4.15 + 1.15 / 2, 3.55 + 1.65 / 2)]:
        _arrow(ax, lx + lw, y_main, rx, y_side)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="v4")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "report" / "figures")
    args = ap.parse_args()
    summary = json.loads((PROJECT_ROOT / "data" / "curation" / "flow" / f"curation_summary_{args.version}.json").read_text())
    stem = args.out / f"fig_4_1_corpus_funnel_{args.version}"
    draw(summary, stem)
    print(f"wrote {stem.with_suffix('.png').relative_to(PROJECT_ROOT)} and .svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
