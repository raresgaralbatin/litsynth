"""Produce a supervisor-facing relabelled barchart of the production
BERTopic + SPECTER outputs.

The supervisor asked for a vertical chart: topics on the x-axis, named only
"Topic 1", "Topic 2", …, paper counts on the y-axis, and a separate legend with
23 reworded topic labels.

This script reads (run_id resolved from the dataset preset, not hardcoded):
  data/outputs/{run_id}/bertopic/topic_info.csv      (counts per topic)
  data/outputs/{run_id}/bertopic/topic_keywords.json (top words per topic;
                                                      used in hover only)

…and writes everything to a NEW folder so the production outputs remain
untouched:

  data/outputs/{run_id}/supervisor_relabeled/
    ├── bar_topics.html        # interactive Plotly; supervisor-ready
    ├── bar_topics.png         # static export (1600 × 900) for email
    ├── topic_labels.csv       # supervisor label ↔ topic_id ↔ count ↔ keywords
    └── legend.md              # the legend on its own, copy/paste-ready

Usage:
    python scripts/supervisor_relabel_barchart.py --dataset csikszentmihalyi

Nothing in this script invents data — counts come from `topic_info.csv`,
keywords come from `topic_keywords.json`, the relabelled names come from
the supervisor's message above. Topic 1 in the chart = topic_id 0 from
BERTopic (1-indexed for the supervisor's convenience).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import PROJECT_ROOT, resolve_run_id, DATASET_PRESETS  # noqa: E402

# Supervisor's reframed labels, in the order she supplied them. Index in
# this list maps to BERTopic topic_id (so "Travel, Tourism, and Experiences"
# is topic_id=0, displayed on the chart as "Topic 1").
SUPERVISOR_LABELS: list[str] = [
    "Travel, Tourism, and Experiences",                  # Topic 1 (topic_id=0)
    "Consumers, Consumption, and Possessions",           # Topic 2 (topic_id=1)
    "Creativity",                                        # Topic 3 (topic_id=2)
    "Games and Gamification",                            # Topic 4 (topic_id=3)
    "Online Experiences and Flow",                       # Topic 5 (topic_id=4)
    "Brands, Marketing, and Experiences",                # Topic 6 (topic_id=5)
    "Workplace and Employees",                           # Topic 7 (topic_id=6)
    "(Social) Media Consumption and Advertising",        # Topic 8 (topic_id=7)
    "Entrepreneurship and Venture Capital",              # Topic 9 (topic_id=8)
    "Customer Service and Service Experiences",          # Topic 10 (topic_id=9)
    "Fashion, Stores, and Products",                     # Topic 11 (topic_id=10)
    "Extended Reality",                                  # Topic 12 (topic_id=11)
    "Mobile Apps",                                       # Topic 13 (topic_id=12)
    "Organizations and Ethics",                          # Topic 14 (topic_id=13)
    "Shopping and Impulse Buying",                       # Topic 15 (topic_id=14)
    "Networks and Innovation",                           # Topic 16 (topic_id=15)
    "Advertising and Creativity",                        # Topic 17 (topic_id=16)
    "Organizations and Leadership",                      # Topic 18 (topic_id=17)
    "Task Performance and Efficiency",                   # Topic 19 (topic_id=18)
    "Sales",                                             # Topic 20 (topic_id=19)
    "Co-creation, Communities, and Innovation",          # Topic 21 (topic_id=20)
    "Sports and Events",                                 # Topic 22 (topic_id=21)
    "Innovation, Design, and Product Development",       # Topic 23 (topic_id=22)
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS),
                        default="csikszentmihalyi",
                        help="Dataset whose production BERTopic outputs to relabel.")
    args = parser.parse_args()

    run_id, _settings, _loader = resolve_run_id(args.dataset)
    bertopic_dir = PROJECT_ROOT / "data" / "outputs" / run_id / "bertopic"
    out_dir = PROJECT_ROOT / "data" / "outputs" / run_id / "supervisor_relabeled"
    if not bertopic_dir.exists():
        raise SystemExit(
            f"No production BERTopic outputs at {bertopic_dir}. "
            f"Run scripts/run_pipeline.py --dataset {args.dataset} first."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- load the BERTopic outputs we ARE allowed to touch (read-only) -----
    topic_info = pd.read_csv(bertopic_dir / "topic_info.csv")
    topic_kw = json.loads((bertopic_dir / "topic_keywords.json").read_text())

    # Drop the -1 outlier row (BERTopic convention; 9 papers in production)
    topics = topic_info[topic_info["Topic"] != -1].copy()
    topics = topics.sort_values("Topic").reset_index(drop=True)

    # Sanity: must have exactly len(SUPERVISOR_LABELS) topics or the
    # mapping is wrong. Fail loudly per CLAUDE.md.
    if len(topics) != len(SUPERVISOR_LABELS):
        raise SystemExit(
            f"Topic-count mismatch: production has {len(topics)} non-outlier "
            f"topics, supervisor supplied {len(SUPERVISOR_LABELS)} labels. "
            "Cannot map without making assumptions about ordering."
        )

    # Per-topic top 8 keywords come from BERTopic's c-TF-IDF output.
    # Used only in the hover tooltip and the CSV — never invented.
    def top_words(tid: int, n: int = 8) -> str:
        rec = topic_kw.get(str(tid), {})
        kws = rec.get("keywords", [])
        return ", ".join(kws[:n])

    topics["supervisor_label"] = SUPERVISOR_LABELS
    topics["display_id"] = [f"Topic {i + 1}" for i in range(len(topics))]
    topics["top_keywords"] = topics["Topic"].apply(top_words)

    # --- 1) topic_labels.csv (records-of-truth for the chart) --------------
    csv_cols = ["display_id", "Topic", "supervisor_label", "Count", "top_keywords"]
    topics[csv_cols].rename(columns={
        "Topic": "bertopic_topic_id",
        "Count": "n_papers",
    }).to_csv(out_dir / "topic_labels.csv", index=False)

    # --- 2) legend.md (copy-paste-ready) -----------------------------------
    n_papers_total = int(topics["Count"].sum())
    legend_lines = [f"# Topic legend — production BERTopic + SPECTER outputs ({args.dataset})",
                    "",
                    f"*(Corpus: {n_papers_total} papers; source folder "
                    f"`{bertopic_dir.relative_to(PROJECT_ROOT)}/`. Topic IDs reindexed "
                    f"from 0-{len(topics)-1} to 1-{len(topics)} for display; "
                    "outlier papers (topic -1) excluded.)*",
                    "",
                    "| # | Topic | Papers |",
                    "|---|---|---|"]
    for _, r in topics.iterrows():
        legend_lines.append(
            f"| {r['display_id']} | {r['supervisor_label']} | {int(r['Count'])} |"
        )
    (out_dir / "legend.md").write_text("\n".join(legend_lines))

    # --- 3) interactive Plotly chart ---------------------------------------
    # Vertical bars: topic on x, paper count on y; supervisor's reframed
    # name is in the hover + the side legend. A discrete colour per topic
    # so the legend chips read at a glance.
    import plotly.graph_objects as go
    from plotly.colors import qualitative

    palette = (qualitative.Alphabet + qualitative.Light24)[:len(topics)]

    fig = go.Figure()
    for i, (_, r) in enumerate(topics.iterrows()):
        fig.add_trace(go.Bar(
            x=[r["display_id"]],
            y=[int(r["Count"])],
            name=f"{r['display_id']}: {r['supervisor_label']}",
            marker_color=palette[i],
            hovertemplate=(
                f"<b>{r['display_id']}</b><br>"
                f"{r['supervisor_label']}<br>"
                f"Papers: {int(r['Count'])}<br>"
                f"Top keywords: {r['top_keywords']}<extra></extra>"
            ),
        ))

    fig.update_layout(
        title=dict(
            text="BERTopic + SPECTER — paper counts per topic<br>"
                 "<sub>Production run on 1,860 curated abstracts "
                 "(Csikszentmihalyi 1975 citing corpus)</sub>",
            x=0.5, xanchor="center",
        ),
        xaxis=dict(title="Topic", tickangle=-45,
                   categoryorder="array",
                   categoryarray=topics["display_id"].tolist()),
        yaxis=dict(title="Number of papers"),
        legend=dict(
            title="Topic labels",
            orientation="v", x=1.02, y=1.0,
            font=dict(size=11),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="rgba(0,0,0,0.2)", borderwidth=1,
        ),
        bargap=0.2, template="plotly_white",
        width=1600, height=900,
        margin=dict(l=60, r=560, t=80, b=120),
    )

    fig.write_html(str(out_dir / "bar_topics.html"),
                   include_plotlyjs="cdn", full_html=True)

    # --- 4) static PNG (for email / slides) --------------------------------
    try:
        fig.write_image(str(out_dir / "bar_topics.png"),
                        width=1600, height=900, scale=2)
        png_status = "saved"
    except Exception as exc:
        png_status = f"skipped ({exc})"

    print(f"Saved supervisor deliverables to {out_dir.relative_to(PROJECT_ROOT)}/")
    print(f"  - bar_topics.html (interactive)")
    print(f"  - bar_topics.png  ({png_status})")
    print(f"  - topic_labels.csv")
    print(f"  - legend.md")


if __name__ == "__main__":
    main()
