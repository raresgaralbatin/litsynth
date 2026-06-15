"""Jupyter widget — interactive RAG over the corpus, inline in a notebook.

Usage in any Jupyter notebook:

    from src.rag.widget import RagWidget
    RagWidget()  # renders the widget; the cell's output is the live UI

The first query loads the retriever (~3s); subsequent queries are fast.
Filter controls: year-range slider, BERTopic topic IDs, run picker.
Results render below with each paper expandable to its abstract.

Mock fallback active when ANTHROPIC_API_KEY is unset (same pattern as
the rest of the project).
"""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import ipywidgets as widgets
from IPython.display import HTML, clear_output, display

from src.dashboard.utils.discovery import RunInfo, discover_runs
from src.rag.api import RagAnswer
from src.rag.retriever import HybridRetriever, RetrievedPaper
from src.rag.settings import RagSettings
from src.rag.synthesizer import Synthesizer

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "rag.yaml"
OUTPUTS_ROOT = PROJECT_ROOT / "data" / "outputs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ---- cached retriever -------------------------------------------------------


@lru_cache(maxsize=4)
def _retriever_for(run_id: str) -> HybridRetriever:
    """Per-run retriever; cached so the SPECTER model stays warm."""
    settings = RagSettings.from_yaml(DEFAULT_CONFIG)
    return HybridRetriever(
        settings=settings,
        run_dir=OUTPUTS_ROOT / run_id,
        processed_dir=PROCESSED_DIR,
        run_id=run_id,
    )


# ---- widget -----------------------------------------------------------------


class RagWidget:
    """Notebook-friendly RAG widget.

    Display the widget by instantiating it — the constructor returns the
    composed ipywidget hierarchy and triggers IPython.display.display() so
    the cell's output area renders the interactive UI.
    """

    def __init__(self, default_run_id: str | None = None) -> None:
        registry = discover_runs(OUTPUTS_ROOT)
        if registry.is_empty:
            display(HTML(
                "<div style='padding:1rem;border-left:3px solid #f59e0b;"
                "background:#fef3c7;color:#92400e;border-radius:4px;'>"
                "<strong>No runs found.</strong> Run the pipeline first:<br/>"
                "<code>python scripts/run_pipeline.py --dataset flow</code>"
                "</div>"
            ))
            return

        self._runs: list[RunInfo] = list(registry.runs)
        self._build_controls(default_run_id)
        display(self._root)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_controls(self, default_run_id: str | None) -> None:
        chosen_run = (
            next((r for r in self._runs if r.run_id == default_run_id), self._runs[0])
            if default_run_id else self._best_default_run()
        )

        # Run picker
        self._run_picker = widgets.Dropdown(
            options=[(r.display_name, r.run_id) for r in self._runs],
            value=chosen_run.run_id,
            description="Run:",
            layout=widgets.Layout(width="auto"),
        )

        # Year range
        year_min = chosen_run.year_min or 1975
        year_max = chosen_run.year_max or 2026
        self._year_slider = widgets.IntRangeSlider(
            value=(year_min, year_max),
            min=year_min,
            max=year_max,
            description="Years:",
            continuous_update=False,
            layout=widgets.Layout(width="100%"),
        )

        # Topic IDs
        self._topic_box = widgets.Text(
            value="",
            placeholder="optional: BERTopic topic IDs, e.g. 0,5,12",
            description="Topics:",
            layout=widgets.Layout(width="100%"),
        )

        # Question + ask button
        self._question = widgets.Textarea(
            value="",
            placeholder="Ask a natural-language question about the corpus …",
            description="Question:",
            layout=widgets.Layout(width="100%", height="80px"),
        )
        self._ask_btn = widgets.Button(
            description="Ask",
            button_style="primary",
            icon="search",
            layout=widgets.Layout(width="120px"),
        )
        self._ask_btn.on_click(self._on_ask)

        # Results pane
        self._results_out = widgets.Output(
            layout=widgets.Layout(width="100%", margin="1rem 0 0 0"),
        )

        # Layout
        header = widgets.HTML(
            "<h3 style='margin:0 0 0.5rem 0;font-family:Inter,sans-serif;'>"
            "🔍 RAG over the research corpus</h3>"
            "<p style='margin:0 0 1rem 0;color:#64748b;font-size:0.9rem;'>"
            "Hybrid retrieval (BM25 + SPECTER + RRF) → LLM cited answer.</p>"
        )
        filters = widgets.VBox([self._run_picker, self._year_slider, self._topic_box])
        question_row = widgets.HBox([self._question, self._ask_btn])
        self._root = widgets.VBox([header, filters, question_row, self._results_out])

    # ------------------------------------------------------------------
    # Defaults
    # ------------------------------------------------------------------

    def _best_default_run(self) -> RunInfo:
        """Most-tracks run wins (innovation tracks weighted 2×), tiebreak by paper count."""
        def _score(r: RunInfo) -> tuple[int, int]:
            return (
                int(r.has_bertopic) + int(r.has_classical) + int(r.has_cooccurrence)
                + 2 * int(r.has_consensus) + 2 * int(r.has_drift),
                r.n_papers or 0,
            )
        return max(self._runs, key=_score)

    # ------------------------------------------------------------------
    # Ask handler
    # ------------------------------------------------------------------

    def _on_ask(self, _button: Any) -> None:
        q = self._question.value.strip()
        if not q:
            return
        with self._results_out:
            clear_output()
            display(HTML(
                "<div style='color:#64748b;'>Retrieving + synthesizing…</div>"
            ))
            try:
                answer = self._ask(q)
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                clear_output()
                display(HTML(
                    f"<div style='color:#dc2626;'>Query failed: {exc}</div>"
                ))
                return
            clear_output()
            display(HTML(self._render(answer)))

    def _ask(self, question: str) -> RagAnswer:
        run_id = self._run_picker.value
        year_start, year_end = self._year_slider.value
        topic_ids = self._parse_topic_ids(self._topic_box.value)

        settings = RagSettings.from_yaml(DEFAULT_CONFIG)
        retriever = _retriever_for(run_id)
        retrieved = retriever.retrieve(
            question, year_start=year_start, year_end=year_end, topic_ids=topic_ids,
        )
        synthesis = Synthesizer(settings).synthesize(question, retrieved)
        return RagAnswer(
            question=question,
            retrieved=retrieved,
            synthesis=synthesis,
            settings_path=str(DEFAULT_CONFIG),
            timestamp=datetime.now(timezone.utc).isoformat(),
            filters_applied={
                k: v for k, v in {
                    "year_start": year_start, "year_end": year_end,
                    "topic_ids": topic_ids, "run_id": run_id,
                }.items() if v is not None
            },
        )

    @staticmethod
    def _parse_topic_ids(s: str) -> list[int] | None:
        s = s.strip()
        if not s:
            return None
        try:
            return [int(t.strip()) for t in s.split(",") if t.strip()]
        except ValueError:
            return None

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self, answer: RagAnswer) -> str:
        mock_note = (
            "<div style='background:#dbeafe;border-left:3px solid #2563eb;"
            "padding:0.5rem 0.75rem;margin-bottom:1rem;border-radius:4px;"
            "color:#1e40af;font-size:0.85rem;'>"
            "Mock mode. Set <code>ANTHROPIC_API_KEY</code> + "
            "<code>synthesis.mock=false</code> in <code>config/rag.yaml</code> "
            "for real Claude responses."
            "</div>" if answer.synthesis.used_mock else ""
        )

        # Answer card
        answer_html = (
            f"{mock_note}"
            f"<div style='font-family:Inter,sans-serif;'>"
            f"<h4 style='margin:0 0 0.5rem 0;'>Answer</h4>"
            f"<div style='background:#f8fafc;border:1px solid #e2e8f0;"
            f"border-radius:6px;padding:1rem;white-space:pre-wrap;'>"
            f"{_escape(answer.synthesis.answer_text)}</div>"
            f"</div>"
        )

        # Papers list
        papers_html = self._render_papers(answer.retrieved)

        return f"<div style='font-family:Inter,sans-serif;'>{answer_html}{papers_html}</div>"

    def _render_papers(self, retrieved: list[RetrievedPaper]) -> str:
        if not retrieved:
            return ""
        rows = []
        for i, rp in enumerate(retrieved, start=1):
            year = rp.paper.year if rp.paper.year is not None else "n/a"
            title = _escape(rp.paper.title or "(untitled)")
            authors = "; ".join(rp.paper.authors[:3])
            if len(rp.paper.authors) > 3:
                authors += ", et al."
            authors_html = (
                f"<div style='color:#64748b;font-size:0.85rem;'>{_escape(authors)}</div>"
                if authors else ""
            )
            doi_html = _safe_doi_html(rp.paper.doi)
            rows.append(
                f"<details style='border:1px solid #e2e8f0;border-radius:6px;"
                f"padding:0.75rem 1rem;margin-bottom:0.5rem;background:#fff;'>"
                f"<summary style='cursor:pointer;font-weight:500;'>"
                f"[{i}] ({year}) {title} "
                f"<span style='color:#64748b;font-weight:400;'>"
                f"&middot; RRF={rp.rrf_score:.4f}</span>"
                f"</summary>"
                f"<div style='margin-top:0.75rem;'>"
                f"{authors_html}{doi_html}"
                f"<div style='margin-top:0.5rem;font-size:0.9rem;line-height:1.5;'>"
                f"{_escape(rp.paper.abstract)}</div>"
                f"</div>"
                f"</details>"
            )
        return (
            f"<div style='margin-top:1.5rem;'>"
            f"<h4 style='margin:0 0 0.5rem 0;'>Ranked papers "
            f"<span style='color:#64748b;font-weight:400;'>({len(retrieved)})</span></h4>"
            f"{''.join(rows)}</div>"
        )


# ---- helpers ----------------------------------------------------------------


def _escape(s: str | None) -> str:
    """Quote-aware HTML escape.

    Wraps stdlib html.escape(s, quote=True) so both attribute and text
    contexts are safe. Quote-aware escaping is what makes
        <a href='{user_value}'>
    safe against user_value = "' onmouseover='alert(1)" or similar.
    """
    return html.escape(s or "", quote=True)


# DOI grammar per https://www.doi.org/the-identifier/resources/handbook/2_numbering/
# 10. prefix, 4-9 digits, a slash, then a suffix from a constrained character set.
# We're slightly more restrictive than the standard (we drop a few rarely-used
# punctuation marks) to keep the regex anchored. Invalid DOIs fall back to
# plain text rendering in _safe_doi_html().
_DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Z0-9]+$", re.IGNORECASE)


def _safe_doi_html(doi: str | None) -> str:
    """Render a DOI either as a clickable doi.org link (if it matches the
    grammar) or as escaped plain text. Never interpolates an unvalidated
    value into an href."""
    if not doi:
        return ""
    if not _DOI_RE.match(doi):
        # Malformed DOI — render as plain escaped text, don't link out.
        return (
            f"<div style='font-size:0.85rem;'>DOI: "
            f"{_escape(doi)} "
            f"<span style='color:#94a3b8;font-size:0.75rem;'>(malformed)</span>"
            f"</div>"
        )
    safe = _escape(doi)
    return (
        f"<div style='font-size:0.85rem;'>DOI: "
        f"<a href=\"https://doi.org/{safe}\" target=\"_blank\" rel=\"noopener noreferrer\">"
        f"{safe}</a></div>"
    )


__all__ = ["RagWidget"]
