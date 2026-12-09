"""High-level RAG entry point.

Usage:
    from litsynth.rag import answer
    result = answer("What is the role of flow in gaming?")
    print(result.synthesis.answer_text)
    for p in result.retrieved:
        print(p.paper.uid, p.rrf_score)

The first call loads the corpus + SPECTER model (~1-3 s). Subsequent calls
reuse the same in-process retriever and are fast.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from litsynth.rag.retriever import HybridRetriever, RetrievedPaper
from litsynth.rag.settings import RagSettings
from litsynth.rag.synthesizer import SynthesisResult, Synthesizer

logger = logging.getLogger(__name__)


# ---- result dataclass --------------------------------------------------------


@dataclass
class RagAnswer:
    """Full answer object — retrieved papers + LLM synthesis + provenance."""

    question: str
    retrieved: list[RetrievedPaper]
    synthesis: SynthesisResult
    settings_path: str
    timestamp: str
    filters_applied: dict = field(default_factory=dict)


# ---- top-level singletons ----------------------------------------------------

_retriever_cache: dict[str, HybridRetriever] = {}
_retriever_lock = threading.Lock()


def _get_retriever(
    settings: RagSettings, run_dir: Path, processed_dir: Path, run_id: str
) -> HybridRetriever:
    """Process-local cache so the first answer() call loads, subsequent reuse."""
    key = f"{run_dir}|{processed_dir}|{run_id}"
    with _retriever_lock:
        if key not in _retriever_cache:
            _retriever_cache[key] = HybridRetriever(
                settings=settings,
                run_dir=run_dir,
                processed_dir=processed_dir,
                run_id=run_id,
            )
        return _retriever_cache[key]


# ---- entry point -------------------------------------------------------------


def answer(
    question: str,
    *,
    config_path: Path | str = "config/rag.yaml",
    run_dir: Path | str = "data/outputs/fed396d79c96",
    processed_dir: Path | str = "data/processed",
    run_id: str = "fed396d79c96",
    year_start: int | None = None,
    year_end: int | None = None,
    topic_ids: list[int] | None = None,
    save: bool | None = None,
) -> RagAnswer:
    """Answer a question via retrieval + LLM synthesis.

    Parameters mirror config/rag.yaml; supplying explicit kwargs overrides the
    config's filter defaults. ``save`` defaults to ``settings.output.save_per_query``
    if not set.
    """
    config_path = Path(config_path)
    run_dir = Path(run_dir)
    processed_dir = Path(processed_dir)

    settings = RagSettings.from_yaml(config_path)
    filters = _resolve_filters(settings, year_start, year_end, topic_ids)

    retriever = _get_retriever(settings, run_dir, processed_dir, run_id)
    retrieved = retriever.retrieve(
        question,
        year_start=filters["year_start"],
        year_end=filters["year_end"],
        topic_ids=filters["topic_ids"],
    )
    logger.info("Retrieved %d papers for question: %r", len(retrieved), question)

    synthesizer = Synthesizer(settings)
    synthesis = synthesizer.synthesize(question, retrieved)

    result = RagAnswer(
        question=question,
        retrieved=retrieved,
        synthesis=synthesis,
        settings_path=str(config_path),
        timestamp=datetime.now(UTC).isoformat(),
        filters_applied={k: v for k, v in filters.items() if v is not None and v != []},
    )

    if save if save is not None else settings.output.save_per_query:
        _log_to_disk(result, run_dir, settings)

    return result


# ---- filter merge ------------------------------------------------------------


def _resolve_filters(
    settings: RagSettings,
    year_start: int | None,
    year_end: int | None,
    topic_ids: list[int] | None,
) -> dict:
    """Merge explicit kwargs with config defaults. Explicit kwargs win."""
    yr = settings.filters.year_range
    tf = settings.filters.topic_filter
    return {
        "year_start": year_start if year_start is not None else (yr.start if yr.enabled else None),
        "year_end": year_end if year_end is not None else (yr.end if yr.enabled else None),
        "topic_ids": topic_ids if topic_ids is not None else (tf.bertopic_topic_ids if tf.enabled else None),
    }


# ---- logging to disk ---------------------------------------------------------


def _log_to_disk(result: RagAnswer, run_dir: Path, settings: RagSettings) -> None:
    """Persist the Q+A pair as a timestamped JSON. Disabled if log_subfolder None."""
    if settings.output.log_subfolder is None:
        return
    log_dir = run_dir / settings.output.log_subfolder
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = result.timestamp.replace(":", "-").replace(".", "-")
    out_path = log_dir / f"query_{stem}.json"
    payload = {
        "question": result.question,
        "filters_applied": result.filters_applied,
        "timestamp": result.timestamp,
        "settings_path": result.settings_path,
        "retrieved": [
            {
                "uid": rp.paper.uid,
                "title": rp.paper.title,
                "year": rp.paper.year,
                "authors": rp.paper.authors,
                "doi": rp.paper.doi,
                "bertopic_topic_id": rp.paper.bertopic_topic_id,
                "rrf_score": rp.rrf_score,
                "bm25_rank": rp.bm25_rank,
                "dense_rank": rp.dense_rank,
            }
            for rp in result.retrieved
        ],
        "synthesis": asdict(result.synthesis),
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Q+A logged to %s", out_path)


__all__ = ["answer", "RagAnswer", "RetrievedPaper"]
