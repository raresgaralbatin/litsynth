"""Reusable headline-metric strip — used on Overview, drilldown headers, etc."""

from __future__ import annotations

import streamlit as st


def render_metric_strip(items: list[tuple[str, str]]) -> None:
    """Render up to N columns of metrics.

    Each item is (label, value). Long values are truncated; pass formatted
    strings rather than raw numbers.
    """
    if not items:
        return
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)
