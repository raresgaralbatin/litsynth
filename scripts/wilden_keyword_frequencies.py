"""Reproduce Wilden et al. (2018) Figures 3a/3b/4a/4b on our corpus.

Wilden text-mined all citing-article abstracts to track the frequency of:

  Figure 3   — exploration, exploitation, ambidexterity (the three core terms)
  Figure 4a  — March's exploration-related keywords:
               search, variation, risk-taking, experimentation, play,
               flexibility, discovery, innovation
  Figure 4b  — March's exploitation-related keywords:
               refinement, choice, production, efficiency, selection,
               implementation, execution

For each year we count the number of abstracts in which each keyword family
appears at least once (matching is case-insensitive on word stems, e.g.
"explor" hits exploration, exploring, explorative, etc.). This is a simpler
counter than Wilden's — they manually verified each occurrence — but it's
the same exercise on the same kind of data, and the per-year *shapes* are
directly comparable to their published figures.

Outputs (per run):
    wilden_keyword_frequencies.csv  — long-form (year, family, n_papers)
    figure3_core_terms.html         — Plotly line chart (Wilden Fig 3a)
    figure4a_exploration_keywords.html
    figure4b_exploitation_keywords.html

Usage:
    python scripts/wilden_keyword_frequencies.py --dataset wilden
    python scripts/wilden_keyword_frequencies.py --dataset csikszentmihalyi
    python scripts/wilden_keyword_frequencies.py --dataset flow
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("wilden_kw")


DATASET_PRESETS = {
    "flow":   ("config/base.yaml",        "data/raw/wos.xls",
               "config/sources/wos.yaml", "wos"),
    "wilden": ("config/wilden_base.yaml", "data/raw/wilden_source_enhanced",
               "config/sources/wos.yaml", "wos"),
    "csikszentmihalyi": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
}


# ---------------------------------------------------------------------------
# Keyword families
# ---------------------------------------------------------------------------
# Patterns: anchored on word boundaries, regex-compiled per-family.
# We deliberately use morphology-tolerant *stems* rather than full word lists,
# the same idea as Wilden's footnote 4 (e.g. exploration ∋ explor*; refinement
# ∋ refin*). This catches inflections without needing a manually curated list.

FIG3_FAMILIES: dict[str, list[str]] = {
    "exploration":    [r"\bexplor\w*"],
    "exploitation":   [r"\bexploit\w*"],
    "ambidexterity":  [r"\bambidex\w*"],
}

FIG4A_EXPLORATION: dict[str, list[str]] = {
    "search":          [r"\bsearch\w*"],
    "variation":       [r"\bvariation\w*", r"\bvary\b", r"\bvaries\b", r"\bvarying\b"],
    "risk-taking":     [r"\brisk[ -]tak\w*"],
    "experimentation": [r"\bexperiment\w*"],
    "play":            [r"\bplay\b", r"\bplays\b", r"\bplaying\b", r"\bplayed\b"],
    "flexibility":     [r"\bflexib\w*"],
    "discovery":       [r"\bdiscover\w*"],
    "innovation":      [r"\binnovat\w*"],
}

FIG4B_EXPLOITATION: dict[str, list[str]] = {
    "refinement":     [r"\brefin\w*"],
    "choice":         [r"\bchoice\w*", r"\bchoos\w*", r"\bchose\w*"],
    "production":     [r"\bproduct(?:ion|ions|ive|ivity|iv\w*)\b",
                       r"\bproduc(?:e|es|ed|ing)\b"],
    "efficiency":     [r"\befficien\w*"],
    "selection":      [r"\bselect\w*"],
    "implementation": [r"\bimplement\w*"],
    "execution":      [r"\bexecut\w*"],
}


def _compile_family(patterns: list[str]) -> re.Pattern:
    return re.compile("|".join(patterns), re.IGNORECASE)


def _matches_any(text: str, regex: re.Pattern) -> bool:
    return bool(regex.search(text or ""))


def _count_matches(text: str, regex: re.Pattern) -> int:
    """Total occurrences (not unique abstracts) — closer to Wilden's 'number
    of relevant text sections' since Leximancer counts per 2-sentence block."""
    return len(regex.findall(text or ""))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_family_lines(df_long: pd.DataFrame, families: dict[str, list[str]],
                       title: str, out_html: Path,
                       y_col: str = "n_occurrences",
                       y_label: str = "Number of relevant text sections "
                                       "(total occurrences across abstracts)") -> None:
    """Plot one line per family, summed per year. `y_col` defaults to
    `n_occurrences` to match Wilden's "number of relevant text sections"."""
    import plotly.graph_objects as go
    sub = df_long[df_long["family"].isin(families)]
    if sub.empty:
        log.warning("No data for %s; skipping plot.", title)
        return
    fig = go.Figure()
    for fam in families:
        s = sub[sub["family"] == fam].sort_values("year")
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s["year"], y=s[y_col],
            mode="lines+markers", name=fam,
            hovertemplate=(
                "%{x}<br>"
                f"{fam}: %{{y}} occurrences"
                "<extra></extra>"
            ),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title=y_label,
        template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
        margin=dict(b=110),
    )
    fig.write_html(str(out_html))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dataset: str) -> None:
    # Guard: this script's hardcoded vocabulary (exploration, exploitation,
    # ambidexterity, search, variation, risk-taking, refinement, choice,
    # production, efficiency, …) comes from March 1991 organizational
    # learning. It IS the right vocabulary for the Wilden corpus (which
    # cites March 1991 directly) — but it has NO thematic relevance for
    # the Csikszentmihalyi flow-theory corpus, where the analogous concepts
    # would be autotelic experience, challenge-skill balance, intrinsic
    # motivation, etc. Running this script on csik produced noise figures
    # that misled readers. Require explicit --i-know-this-is-wilden-only
    # to run on anything other than the wilden corpus.
    if dataset != "wilden":
        log.error(
            "This script's keyword families (exploration/exploitation/"
            "ambidexterity + March 1991 sub-keywords) are Wilden-specific. "
            "Running on dataset=%r produces meaningless figures. If you have "
            "a deliberate methodological reason to run on a non-Wilden "
            "corpus (e.g. showing the contrast in a methodology section), "
            "re-invoke with the explicit confirmation flag --override.",
            dataset,
        )
        raise SystemExit(2)

    cfg_path, data_rel, src_cfg_rel, loader_type = DATASET_PRESETS[dataset]
    config_path  = project_root / cfg_path
    data_path    = project_root / data_rel
    src_cfg_path = project_root / src_cfg_rel

    from src.config import get_settings, load_source_config

    settings = get_settings(config_path)
    source_cfg = load_source_config(src_cfg_path)
    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(source_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(source_cfg, settings)

    run_id = loader.compute_run_id(data_path, src_cfg_path)
    out_dir = project_root / "data" / "outputs" / run_id / "cooccurrence"
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Dataset: %s, run_id: %s", dataset, run_id)

    # Load papers (forces full re-ingest; cheap compared to spaCy)
    papers = loader.load(data_path)
    # We want every paper that has either title or abstract — Wilden ran on
    # abstracts only, but we report both to be transparent.
    rows = []
    for p in papers:
        if p.year is None:
            continue
        # Match on abstract+title concatenated so a keyword in either field
        # counts; abstract dominates anyway because it's much longer.
        text = " ".join(filter(None, [p.title, p.abstract]))
        if not text.strip():
            continue
        rows.append({"year": int(p.year), "text": text})
    df = pd.DataFrame(rows)
    log.info("Counting on %d papers with text, year range %d–%d",
             len(df), df["year"].min(), df["year"].max())

    # Compile all family regexes once
    all_families = {**FIG3_FAMILIES, **FIG4A_EXPLORATION, **FIG4B_EXPLOITATION}
    regexes = {fam: _compile_family(pats) for fam, pats in all_families.items()}

    # Per-paper per-family hits → long-form per-year totals.
    # We compute BOTH:
    #   n_papers       — unique abstracts containing ≥1 match (binary per paper)
    #   n_occurrences  — total number of matches across the year (Wilden's
    #                    "number of relevant text sections" is closer to this)
    records = []
    by_year = df.groupby("year")
    for year, sub in by_year:
        n_total = len(sub)
        for fam, rx in regexes.items():
            n_hits  = int(sub["text"].apply(lambda t: _matches_any(t, rx)).sum())
            n_occur = int(sub["text"].apply(lambda t: _count_matches(t, rx)).sum())
            records.append({
                "year": int(year),
                "family": fam,
                "n_papers": n_hits,
                "n_occurrences": n_occur,
                "n_papers_total_year": n_total,
                "pct_of_year": round(100.0 * n_hits / n_total, 2) if n_total else 0.0,
            })
    long_df = pd.DataFrame(records).sort_values(["year", "family"]).reset_index(drop=True)

    csv_path = out_dir / "wilden_keyword_frequencies.csv"
    long_df.to_csv(csv_path, index=False)
    log.info("Saved %s (%d rows)", csv_path.relative_to(project_root), len(long_df))

    # Plots
    _plot_family_lines(
        long_df, FIG3_FAMILIES,
        title="Figure 3 equivalent — exploration / exploitation / ambidexterity "
              f"in {dataset} abstracts ({long_df['year'].min()}-{long_df['year'].max()})",
        out_html=out_dir / "figure3_core_terms.html",
    )
    _plot_family_lines(
        long_df, FIG4A_EXPLORATION,
        title=f"Figure 4a equivalent — March's exploration keywords "
              f"in {dataset} abstracts",
        out_html=out_dir / "figure4a_exploration_keywords.html",
    )
    _plot_family_lines(
        long_df, FIG4B_EXPLOITATION,
        title=f"Figure 4b equivalent — March's exploitation keywords "
              f"in {dataset} abstracts",
        out_html=out_dir / "figure4b_exploitation_keywords.html",
    )
    log.info("Wrote plots: figure3_core_terms.html, figure4a_*, figure4b_*")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True
    )
    args = parser.parse_args()
    main(args.dataset)
