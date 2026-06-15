"""Variant runs page — side-by-side comparison of configuration alternatives.

A tool user investigating "which BERTopic embedding should I use on my
corpus?" can compare K, c_v, outlier rate across the variant subfolders
their pipeline has produced.

Auto-discovers variant subfolders matching ``bertopic_*`` /
``cooccurrence_*`` / ``classical_*`` under the active run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard import cache
from src.dashboard.components.paper_modal import render_modal_if_open
from src.dashboard.components.run_selector import render_run_selector
from src.dashboard.theme import page_hero
from src.dashboard.utils.discovery import RunInfo

logger = logging.getLogger(__name__)

_NO_SUMMARIES_MSG = "Found variant folders but couldn't read their summaries."


def render() -> None:
    page_hero(
        title="Variant runs",
        subtitle=(
            "Compare alternative configurations side by side. The pipeline writes "
            "each variant to a suffixed subfolder (e.g. `bertopic_specter2/`) so "
            "you can keep production untouched while exploring."
        ),
        accent="Compare",
    )

    run = render_run_selector()
    if run is None:
        return
    render_modal_if_open(run, "variants")

    tabs = st.tabs(["BERTopic", "Cooccurrence", "Classical"])
    with tabs[0]:
        _render_bertopic_variants(run)
    with tabs[1]:
        _render_cooccurrence_variants(run)
    with tabs[2]:
        _render_classical_variants(run)


def _render_bertopic_variants(run: RunInfo) -> None:
    base = ["bertopic"] if run.has_bertopic else []
    all_variants = base + list(run.bertopic_variants)
    if not all_variants:
        st.info("No BERTopic variants on disk yet.")
        return
    rows = []
    for v in all_variants:
        info = _bertopic_variant_summary(run.path, v)
        if info is not None:
            rows.append(info)
    if not rows:
        st.warning(_NO_SUMMARIES_MSG)
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
    with st.expander("How to add a variant"):
        st.markdown(
            "```\n"
            "python scripts/run_bertopic_variant.py \\\n"
            "  --dataset YOUR_DATASET \\\n"
            "  --embedding allenai/specter2_base \\\n"
            "  --loader-kind transformers \\\n"
            "  --suffix specter2\n"
            "```"
        )


def _bertopic_variant_summary(run_path: Path, variant: str) -> dict | None:
    """Pull headline numbers from a bertopic_* folder."""
    try:
        info_df = cache.cached_bertopic_topic_info(str(run_path), variant)
    except FileNotFoundError:
        return None
    k = int((info_df["Topic"].astype(int) >= 0).sum())
    outlier_row = info_df[info_df["Topic"] == -1]
    outlier_count = int(outlier_row["Count"].iloc[0]) if not outlier_row.empty else 0
    run_summary = run_path / variant / "run_summary.json"
    extras: dict = {}
    if run_summary.exists():
        try:
            data = json.loads(run_summary.read_text(encoding="utf-8"))
            extras["embedding"] = data.get("embedding") or "—"
            if data.get("params"):
                p = data["params"]
                extras["params (mc/nn/ms)"] = (
                    f"{p.get('min_cluster_size','?')}/{p.get('n_neighbors','?')}"
                    f"/{p.get('min_samples','?')}"
                )
            extras["c_v"] = round(float(data.get("c_v")), 3) if "c_v" in data else "—"
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read %s: %s", run_summary, exc)
    return {
        "Variant": variant,
        "K (topics)": k,
        "Outliers": outlier_count,
        **extras,
    }


def _render_cooccurrence_variants(run: RunInfo) -> None:
    base = ["cooccurrence"] if run.has_cooccurrence else []
    all_variants = base + list(run.cooccurrence_variants)
    if not all_variants:
        st.info("No cooccurrence variants on disk yet.")
        return
    rows = []
    for v in all_variants:
        info = _cooccurrence_variant_summary(run.path, v)
        if info is not None:
            rows.append(info)
    if not rows:
        st.warning(_NO_SUMMARIES_MSG)
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with st.expander("How to add a variant"):
        st.markdown(
            "```\n"
            "python scripts/run_cooccurrence_variant.py \\\n"
            "  --dataset YOUR_DATASET \\\n"
            "  --variant combined_v2\n"
            "```"
        )


def _cooccurrence_variant_summary(run_path: Path, variant: str) -> dict | None:
    try:
        summary = cache.cached_cooccurrence_summary(str(run_path), variant)
    except FileNotFoundError:
        return None
    n_communities = len(summary)
    stability_path = run_path / variant / "stability_summary.json"
    extras: dict = {}
    if stability_path.exists():
        try:
            data = json.loads(stability_path.read_text(encoding="utf-8"))
            extras["Modularity"] = round(float(data.get("modularity", {}).get("mean", 0)), 3)
            extras["ARI to canonical"] = round(float(data.get("mean_ari_to_main", 0)), 3)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read %s: %s", stability_path, exc)
    return {"Variant": variant, "Communities": n_communities, **extras}


def _render_classical_variants(run: RunInfo) -> None:
    base = ["classical"] if run.has_classical else []
    all_variants = base + list(run.classical_variants)
    if not all_variants:
        st.info("No classical variants on disk yet.")
        return
    rows = []
    for v in all_variants:
        for method in ("nmf", "lda", "lsa"):
            try:
                words = cache.cached_classical_topic_words(str(run.path), method, v)
            except FileNotFoundError:
                continue
            rows.append({
                "Variant": v,
                "Method": method.upper(),
                "K": len(words),
            })
    if not rows:
        st.warning(_NO_SUMMARIES_MSG)
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
