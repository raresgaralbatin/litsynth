"""Supervisor-friendly tabular views of a cooccurrence community partition.

Produces four files alongside the other cooccurrence-track artefacts:

  community_table.md          — markdown: # | Label | Size | Mean PMI |
                                Intra-cos | Top concepts
  community_table.csv         — same payload, CSV (Excel-friendly)
  community_table.html        — sortable/searchable Plotly Table
  community_year_activity.html — community × year heatmap-as-table
                                (Wilden A5 layout) — only when the
                                connectivity table CSV is present

Each input number is read verbatim from
``<run>/cooccurrence/community_summary.json`` and (when present)
``stability_summary.json`` + ``connectivity_table.csv``. Nothing is
recomputed here.

This module is the in-tree replacement for the older
``scripts/figures/cooccurrence_tables.py`` standalone — that script remains as
a thin CLI shim importing from here so it can still be invoked
ad-hoc on existing run folders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from litsynth.paths import PROJECT_ROOT


def _build_community_dataframe(variant_dir: Path) -> pd.DataFrame:
    """Read community_summary.json and emit one row per substantive
    community (size ≥ 2). Singletons are skipped — they tend to be
    publisher boilerplate or POS-filter slip-throughs."""
    summary = json.loads((variant_dir / "community_summary.json").read_text())
    rows = []
    for c in sorted(summary, key=lambda x: -x["size"]):
        if c["size"] < 2:
            continue
        rows.append({
            "community": f"#{c['id']}",
            "label": c.get("name", "")[:40],
            "size": int(c["size"]),
            "mean_pmi": round(c.get("mean_pmi") or 0.0, 3),
            "intra_cosine": round(c.get("intra_cosine_mean") or 0.0, 3),
            "concepts": ", ".join(c["top_concepts"][:25]),
        })
    return pd.DataFrame(rows)


def _write_markdown(df: pd.DataFrame, variant_dir: Path,
                    header_meta: dict) -> None:
    """One-page markdown community summary for the report."""
    try:
        relative = variant_dir.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        relative = str(variant_dir)
    lines = [
        f"# Cooccurrence communities — {variant_dir.name}",
        "",
        f"**Modularity:** {header_meta['modularity']:.4f}  ",
        f"**Stability ARI:** {header_meta['ari']:.4f}  ",
        f"**Communities (size ≥ 2):** {len(df)} of "
        f"{header_meta['total_communities']} total  ",
        f"**Source:** `{relative}/community_summary.json`",
        "",
        "Each row is one community of the reported partition (the algorithm is recorded in stability_summary.json). *Mean PMI* is the average "
        "PPMI of edges between concepts in the community (higher = "
        "concepts genuinely co-occur). *Intra-cosine* is the mean PPMI-"
        "vector cosine similarity between concept pairs inside the "
        "community (higher = semantically tight).",
        "",
        "| # | Label | Size | Mean PMI | Intra-cos | Top concepts |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['community']} | {r['label']} | {r['size']} | "
            f"{r['mean_pmi']:.3f} | {r['intra_cosine']:.3f} | {r['concepts']} |"
        )
    (variant_dir / "community_table.md").write_text("\n".join(lines))


def _write_csv(df: pd.DataFrame, variant_dir: Path) -> None:
    df.to_csv(variant_dir / "community_table.csv", index=False)


def _write_html_table(df: pd.DataFrame, variant_dir: Path) -> None:
    """Plotly Table rendered as standalone HTML — sortable + searchable."""
    import plotly.graph_objects as go

    fig = go.Figure(data=[go.Table(
        columnwidth=[40, 180, 40, 60, 60, 800],
        header=dict(
            values=["#", "Label", "Size", "Mean PMI", "Intra-cos",
                    "Top concepts (sorted by PPMI rank)"],
            fill_color="#1f4e79",
            font=dict(color="white", size=13),
            align="left",
        ),
        cells=dict(
            values=[df[c] for c in
                    ("community", "label", "size", "mean_pmi",
                     "intra_cosine", "concepts")],
            fill_color=[["#f3f6f9", "#ffffff"] * (len(df) // 2 + 1)],
            align="left",
            font=dict(size=11),
            height=30,
        ),
    )])
    fig.update_layout(
        title=dict(text=f"{variant_dir.name} — communities (sortable)",
                   x=0.5, xanchor="center"),
        margin=dict(l=10, r=10, t=60, b=10),
        height=max(400, 32 * len(df) + 120),
    )
    fig.write_html(str(variant_dir / "community_table.html"),
                   include_plotlyjs="cdn")


def _write_year_activity(variant_dir: Path) -> None:
    """If connectivity_table.csv exists, render community × year activity
    as a Wilden-A5-style sortable HTML table. Cell color encodes the
    percentage-of-papers-in-community intensity (white → deep blue)."""
    ct_path = variant_dir / "connectivity_table.csv"
    if not ct_path.exists():
        return
    df = pd.read_csv(ct_path)
    if "year" not in df.columns:
        return
    df = df.sort_values("year")

    import plotly.graph_objects as go

    year_col = df["year"].astype(int).astype(str)
    theme_cols = [c for c in df.columns if c != "year"]

    def shade(v: Any) -> str:
        v = float(v) if pd.notna(v) else 0.0
        x = min(1.0, max(0.0, v / 100.0))
        r = int(255 - x * (255 - 31))
        g = int(255 - x * (255 - 78))
        b = int(255 - x * (255 - 121))
        return f"rgb({r},{g},{b})"

    cell_colors = [["#f9f9f9"] * len(df)]
    for col in theme_cols:
        cell_colors.append([shade(v) for v in df[col]])

    fig = go.Figure(data=[go.Table(
        columnwidth=[60] + [120] * len(theme_cols),
        header=dict(
            values=["Year"] + [str(c)[:25] for c in theme_cols],
            fill_color="#1f4e79",
            font=dict(color="white", size=12),
            align="center",
        ),
        cells=dict(
            values=[year_col] + [df[c].round(1) for c in theme_cols],
            fill_color=cell_colors,
            align="center",
            font=dict(size=10),
            height=22,
        ),
    )])
    fig.update_layout(
        title=dict(text=f"{variant_dir.name} — community activity by year "
                        "(% of papers; Wilden A5 layout)",
                   x=0.5, xanchor="center"),
        margin=dict(l=10, r=10, t=60, b=10),
        height=max(400, 24 * len(df) + 120),
    )
    fig.write_html(str(variant_dir / "community_year_activity.html"),
                   include_plotlyjs="cdn")


def write_community_tables(variant_dir: Path) -> dict[str, Any] | None:
    """Generate all four supervisor-facing community-table artefacts for
    a single cooccurrence variant directory.

    Returns a small summary dict (modularity / ari / n_communities) on
    success, or None when ``community_summary.json`` is absent.

    This is the public entry point called from
    ``cooccurrence.save_outputs()`` and from the
    ``scripts/figures/cooccurrence_tables.py`` CLI shim. The function is
    side-effect-only on disk; the caller doesn't have to do anything
    with the return value, it's just for logging.
    """
    summary_path = variant_dir / "community_summary.json"
    if not summary_path.exists():
        return None

    stability_path = variant_dir / "stability_summary.json"
    if stability_path.exists():
        s = json.loads(stability_path.read_text())
        modularity = s.get("modularity_mean", float("nan"))
        ari = s.get("mean_ari_to_main", float("nan"))
    else:
        modularity = float("nan")
        ari = float("nan")

    df = _build_community_dataframe(variant_dir)
    total_communities = len(json.loads(summary_path.read_text()))
    header_meta = {"modularity": modularity, "ari": ari,
                   "total_communities": total_communities}

    _write_markdown(df, variant_dir, header_meta)
    _write_csv(df, variant_dir)
    _write_html_table(df, variant_dir)
    _write_year_activity(variant_dir)

    return {
        "modularity": modularity,
        "ari": ari,
        "n_substantive": len(df),
        "total_communities": total_communities,
    }


__all__ = ["write_community_tables"]
