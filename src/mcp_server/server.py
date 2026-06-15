"""MCP server implementation.

Uses the official MCP SDK's FastMCP convenience wrapper. Each @mcp.tool()
function becomes a callable tool in any MCP-compatible client.

The first call to query_corpus() loads the RAG retriever (SPECTER + BM25);
subsequent calls reuse it via @lru_cache.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.dashboard.utils.discovery import discover_runs
from src.rag.retriever import HybridRetriever
from src.rag.settings import RagSettings
from src.rag.synthesizer import Synthesizer

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAG_CONFIG = PROJECT_ROOT / "config" / "rag.yaml"
OUTPUTS_ROOT = PROJECT_ROOT / "data" / "outputs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RUN_ID = "4c3f7a8047df"


mcp = FastMCP("research-synthesis")


# ---- retriever cache --------------------------------------------------------


@lru_cache(maxsize=8)
def _retriever_for(run_id: str) -> HybridRetriever:
    """One retriever per run; kept warm across tool calls."""
    settings = RagSettings.from_yaml(DEFAULT_RAG_CONFIG)
    run_dir = OUTPUTS_ROOT / run_id
    return HybridRetriever(
        settings=settings,
        run_dir=run_dir,
        processed_dir=PROCESSED_DIR,
        run_id=run_id,
    )


# ---- tools ------------------------------------------------------------------


@mcp.tool()
def query_corpus(
    question: str,
    year_start: int | None = None,
    year_end: int | None = None,
    topic_ids: list[int] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Ask a natural-language question about the curated research corpus.

    The corpus is academic abstracts citing Csikszentmihalyi (1975) "flow"
    theory by default. Retrieval is hybrid (BM25 + SPECTER + Reciprocal-
    Rank-Fusion); synthesis is by Claude with citations.

    Args:
        question: Natural-language question (e.g. "How is flow used in VR?").
        year_start: Optional lower bound on publication year.
        year_end: Optional upper bound on publication year.
        topic_ids: Optional list of BERTopic topic IDs to restrict to.
        run_id: Which run on disk to query (default = csikszentmihalyi).

    Returns:
        dict with:
          - answer: The synthesized cited answer (string).
          - papers: List of retrieved papers, each with uid, title, year,
            authors, doi, rrf_score, bm25_rank, dense_rank, abstract.
          - filters_applied: Dict of filters that were active.
    """
    run_id_use = run_id or DEFAULT_RUN_ID
    try:
        retriever = _retriever_for(run_id_use)
    except FileNotFoundError as exc:
        return {
            "error": f"Run {run_id_use!r} not found: {exc}",
            "answer": "",
            "papers": [],
        }
    settings = RagSettings.from_yaml(DEFAULT_RAG_CONFIG)

    retrieved = retriever.retrieve(
        question, year_start=year_start, year_end=year_end, topic_ids=topic_ids,
    )
    synthesis = Synthesizer(settings).synthesize(question, retrieved)

    return {
        "answer": synthesis.answer_text,
        "used_mock": synthesis.used_mock,
        "papers": [
            {
                "uid": rp.paper.uid,
                "title": rp.paper.title,
                "year": rp.paper.year,
                "authors": rp.paper.authors,
                "doi": rp.paper.doi,
                "rrf_score": rp.rrf_score,
                "bm25_rank": rp.bm25_rank,
                "dense_rank": rp.dense_rank,
                "abstract": rp.paper.abstract,
            }
            for rp in retrieved
        ],
        "filters_applied": {
            k: v for k, v in {
                "year_start": year_start, "year_end": year_end,
                "topic_ids": topic_ids, "run_id": run_id_use,
            }.items() if v is not None
        },
    }


@mcp.tool()
def list_runs() -> list[dict[str, Any]]:
    """List all corpus runs available on disk.

    Each entry reports run_id, label (dataset name), papers (count),
    year range, and which analysis tracks have been computed.
    """
    registry = discover_runs(OUTPUTS_ROOT)
    return [
        {
            "run_id": r.run_id,
            "label": r.label,
            "n_papers": r.n_papers,
            "year_min": r.year_min,
            "year_max": r.year_max,
            "has_bertopic": r.has_bertopic,
            "has_classical": r.has_classical,
            "has_cooccurrence": r.has_cooccurrence,
            "has_consensus": r.has_consensus,
            "has_drift": r.has_drift,
        }
        for r in registry.runs
    ]


@mcp.tool()
def get_run_info(run_id: str) -> dict[str, Any]:
    """Return detailed metadata for a single run.

    Args:
        run_id: The 12-character run identifier (sha256-derived).

    Returns:
        Same fields as list_runs() plus variant subfolder counts.
    """
    registry = discover_runs(OUTPUTS_ROOT)
    info = registry.by_id(run_id)
    if info is None:
        return {"error": f"Run {run_id!r} not found in {OUTPUTS_ROOT}"}
    return {
        "run_id": info.run_id,
        "label": info.label,
        "n_papers": info.n_papers,
        "year_min": info.year_min,
        "year_max": info.year_max,
        "tracks_present": list(info.production_tracks_available),
        "has_consensus": info.has_consensus,
        "has_drift": info.has_drift,
        "bertopic_variants": list(info.bertopic_variants),
        "cooccurrence_variants": list(info.cooccurrence_variants),
        "classical_variants": list(info.classical_variants),
    }


def main() -> None:
    """`python -m src.mcp_server` entry point — runs the stdio transport."""
    mcp.run()


__all__ = ["mcp", "main"]
