"""CLI entry point for the RAG system.

Usage:
    python -m src.rag.ask "question" [--year 2020-2026] [--topic 0,5,12] [--no-synthesis]

Reads config from config/rag.yaml by default (override with --config).
Prints the synthesized answer to stdout, followed by the ranked papers list.
JSON output mode (--json) emits the full RagAnswer as JSON, intended for
downstream scripts / dashboards / notebooks.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from src.rag.api import answer


def _parse_year_range(s: str) -> tuple[int | None, int | None]:
    """'2020-2026' → (2020, 2026); '2020-' → (2020, None); '-2010' → (None, 2010)."""
    if "-" not in s:
        raise ValueError(f"Year range must be 'START-END', got {s!r}")
    start_s, end_s = s.split("-", 1)
    start = int(start_s) if start_s.strip() else None
    end = int(end_s) if end_s.strip() else None
    return start, end


def _parse_topic_ids(s: str) -> list[int]:
    """'0,5,12' → [0, 5, 12]."""
    return [int(t.strip()) for t in s.split(",") if t.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="src.rag.ask",
        description="Ask a natural-language question about the corpus.",
    )
    parser.add_argument("question", help="The question (natural language).")
    parser.add_argument("--config", default="config/rag.yaml",
                        help="Path to the RAG config YAML.")
    parser.add_argument("--run-dir", default="data/outputs/4c3f7a8047df",
                        help="Path to the run output folder.")
    parser.add_argument("--processed-dir", default="data/processed",
                        help="Path to the processed-corpus folder.")
    parser.add_argument("--run-id", default="4c3f7a8047df",
                        help="run_id matching the processed-corpus parquet stem.")
    parser.add_argument("--year", type=_parse_year_range, default=None,
                        help="Year range filter, e.g. 2020-2026 / 2020- / -2010.")
    parser.add_argument("--topic", type=_parse_topic_ids, default=None,
                        help="BERTopic topic IDs filter, comma-separated.")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not log the query+answer to rag_log/.")
    parser.add_argument("--json", action="store_true",
                        help="Emit JSON instead of formatted text.")
    parser.add_argument("--verbose", action="store_true",
                        help="Show retriever loading logs on stderr.")
    args = parser.parse_args(argv)

    if args.verbose:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
            stream=sys.stderr,
        )

    year_start, year_end = (args.year if args.year else (None, None))
    result = answer(
        args.question,
        config_path=args.config,
        run_dir=args.run_dir,
        processed_dir=args.processed_dir,
        run_id=args.run_id,
        year_start=year_start,
        year_end=year_end,
        topic_ids=args.topic,
        save=not args.no_save,
    )

    if args.json:
        payload = {
            "question": result.question,
            "filters_applied": result.filters_applied,
            "timestamp": result.timestamp,
            "synthesis": asdict(result.synthesis),
            "retrieved": [
                {
                    "uid": rp.paper.uid,
                    "title": rp.paper.title,
                    "year": rp.paper.year,
                    "authors": rp.paper.authors,
                    "doi": rp.paper.doi,
                    "rrf_score": rp.rrf_score,
                    "bm25_rank": rp.bm25_rank,
                    "dense_rank": rp.dense_rank,
                }
                for rp in result.retrieved
            ],
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    _print_text(result)
    return 0


def _print_text(result) -> None:
    """Human-readable terminal output."""
    print("=" * 78)
    print(f"Question: {result.question}")
    if result.filters_applied:
        print(f"Filters: {result.filters_applied}")
    print("=" * 78)
    print()
    print("ANSWER:")
    print(result.synthesis.answer_text)
    print()
    print("-" * 78)
    print("RANKED PAPERS:")
    print("-" * 78)
    for i, rp in enumerate(result.retrieved, start=1):
        yr = rp.paper.year if rp.paper.year is not None else "n/a"
        title = rp.paper.title or "(untitled)"
        authors = "; ".join(rp.paper.authors[:3])
        if len(rp.paper.authors) > 3:
            authors += ", et al."
        doi = f"  DOI: {rp.paper.doi}" if rp.paper.doi else ""
        print(f"[{i}] ({yr}) {title}")
        if authors:
            print(f"    {authors}")
        if rp.paper.doi:
            print(f"    DOI: {rp.paper.doi}")
        print(f"    RRF={rp.rrf_score:.4f} (bm25={rp.bm25_rank}, dense={rp.dense_rank})")
        print()


if __name__ == "__main__":
    sys.exit(main())
