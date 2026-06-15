"""FastAPI app — exposes the project's RAG + pipeline over HTTP.

Design choices:
  - RAG retriever loaded once at startup via @lru_cache (same pattern as
    src.dashboard.cache.cached_rag_retriever).
  - Pipeline runs as a background subprocess; jobs tracked in-memory (no DB
    needed at this scale).
  - CORS open for localhost — for production add an allowlist.
  - The OpenAPI tags group endpoints in the auto-generated docs.

This is *not* meant to scale to a SaaS — it's the cleanest possible way to
expose the project's primitives to other tools and scripts.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    HealthResponse,
    JobStatus,
    PipelineJob,
    PipelineRunRequest,
    QueryRequest,
    QueryResponse,
    RetrievedPaperSchema,
    SynthesisSchema,
)
from src.rag.retriever import HybridRetriever
from src.rag.settings import RagSettings
from src.rag.synthesizer import Synthesizer

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "rag.yaml"
DEFAULT_RUN_ID = "4c3f7a8047df"

VERSION = "0.1.0"


# ---- app + CORS -------------------------------------------------------------


app = FastAPI(
    title="Computational research-synthesis API",
    description=(
        "REST API for the research-synthesis pipeline. Exposes the RAG "
        "(hybrid retrieval + cited synthesis) and the multi-track pipeline "
        "over HTTP. The accompanying Streamlit dashboard, CLI, and Jupyter "
        "widget all wrap these same primitives."
    ),
    version=VERSION,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:*", "http://127.0.0.1:*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- RAG --------------------------------------------------------------------


@lru_cache(maxsize=8)
def _retriever_for(run_id: str) -> HybridRetriever:
    """One-per-run RAG retriever; the lru_cache keeps the SPECTER model warm."""
    settings = RagSettings.from_yaml(DEFAULT_CONFIG_PATH)
    run_dir = PROJECT_ROOT / "data" / "outputs" / run_id
    processed_dir = PROJECT_ROOT / "data" / "processed"
    return HybridRetriever(
        settings=settings,
        run_dir=run_dir,
        processed_dir=processed_dir,
        run_id=run_id,
    )


@app.post(
    "/api/query",
    tags=["RAG"],
    responses={404: {"description": "Run directory not found on disk."}},
)
def query(body: QueryRequest) -> QueryResponse:
    """Hybrid retrieval (BM25 + SPECTER + RRF) → LLM cited-answer synthesis.

    Falls back to mock synthesis when ANTHROPIC_API_KEY is unset.
    """
    run_id = body.run_id or DEFAULT_RUN_ID
    settings = RagSettings.from_yaml(DEFAULT_CONFIG_PATH)
    try:
        retriever = _retriever_for(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    retrieved = retriever.retrieve(
        body.question,
        year_start=body.year_start,
        year_end=body.year_end,
        topic_ids=body.topic_ids,
    )
    synthesizer = Synthesizer(settings)
    synthesis = synthesizer.synthesize(body.question, retrieved)

    return QueryResponse(
        question=body.question,
        retrieved=[
            RetrievedPaperSchema(
                uid=rp.paper.uid,
                title=rp.paper.title,
                abstract=rp.paper.abstract,
                year=rp.paper.year,
                authors=rp.paper.authors,
                doi=rp.paper.doi,
                rrf_score=rp.rrf_score,
                bm25_rank=rp.bm25_rank,
                dense_rank=rp.dense_rank,
            )
            for rp in retrieved
        ],
        synthesis=SynthesisSchema(
            answer_text=synthesis.answer_text,
            used_mock=synthesis.used_mock,
            model_used=synthesis.model_used,
            input_tokens=synthesis.input_tokens,
            output_tokens=synthesis.output_tokens,
        ),
        filters_applied={
            k: v for k, v in {
                "year_start": body.year_start,
                "year_end": body.year_end,
                "topic_ids": body.topic_ids,
                "run_id": run_id,
            }.items() if v is not None
        },
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# ---- Pipeline ---------------------------------------------------------------


_JOBS: dict[str, PipelineJob] = {}
_JOBS_LOCK = threading.Lock()


def _run_pipeline_subprocess(job: PipelineJob, body: PipelineRunRequest) -> None:
    """Background pipeline runner. Updates job state in-place via _JOBS_LOCK."""
    cmd = [
        sys.executable, "-m", "scripts.run_pipeline",
        "--dataset", body.dataset,
    ]
    # The scripts/run_pipeline.py CLI takes --skip-bertopic / --only-fast flags.
    if body.skip_bertopic:
        cmd.append("--skip-bertopic")
    if body.only_fast:
        cmd.append("--only-fast")

    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=str(PROJECT_ROOT), text=True, bufsize=1,
        )
    except FileNotFoundError as exc:
        _set_status(job.job_id, status="failed", error=f"failed to launch: {exc}")
        return

    log_tail: list[str] = []
    assert proc.stdout is not None  # tame mypy
    for line in proc.stdout:
        line = line.rstrip("\n")
        log_tail.append(line)
        if len(log_tail) > 50:
            log_tail = log_tail[-50:]
        # We update the job's log_tail occasionally rather than on every line —
        # cheap concurrency win.
        with _JOBS_LOCK:
            _JOBS[job.job_id].log_tail = list(log_tail)

    return_code = proc.wait()
    if return_code == 0:
        _set_status(job.job_id, status="done")
    else:
        _set_status(job.job_id, status="failed",
                    error=f"pipeline exited with code {return_code}")


def _set_status(job_id: str, *, status: JobStatus, error: str | None = None) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        job.status = status
        if status in ("done", "failed"):
            job.finished_at = datetime.now(timezone.utc)
        if error is not None:
            job.error = error


@app.post("/api/pipeline/run", tags=["Pipeline"], status_code=202)
def pipeline_run(body: PipelineRunRequest) -> PipelineJob:
    """Kick off a pipeline run as a background job.

    Returns immediately with a job_id; poll GET /api/pipeline/jobs/{job_id}
    for progress. The pipeline runs as a subprocess via
    `python -m scripts.run_pipeline --dataset <name>`.
    """
    job_id = str(uuid.uuid4())
    job = PipelineJob(
        job_id=job_id,
        dataset=body.dataset,
        status="queued",
        started_at=datetime.now(timezone.utc),
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    # Mark running before starting the thread to avoid the "queued→done" race.
    _set_status(job_id, status="running")
    threading.Thread(
        target=_run_pipeline_subprocess, args=(job, body),
        daemon=True, name=f"pipeline-{job_id[:8]}",
    ).start()
    return job


@app.get(
    "/api/pipeline/jobs/{job_id}",
    tags=["Pipeline"],
    responses={404: {"description": "Job not found (already evicted or never existed)."}},
)
def pipeline_job(job_id: str) -> PipelineJob:
    """Poll status of a pipeline job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"job {job_id!r} not found")
    return job


@app.get("/api/pipeline/jobs", tags=["Pipeline"])
def pipeline_jobs() -> list[PipelineJob]:
    """List all jobs in memory (newest last)."""
    with _JOBS_LOCK:
        return sorted(_JOBS.values(), key=lambda j: j.started_at)


# ---- Meta -------------------------------------------------------------------


@app.get("/api/health", tags=["Meta"])
def health() -> HealthResponse:
    """Lightweight readiness probe — does NOT load the retriever.

    `rag_loaded` reflects whether the lru_cache has any retriever resident
    (any prior call has loaded SPECTER + BM25 for at least one run).
    """
    info = _retriever_for.cache_info()
    return HealthResponse(
        status="ok",
        version=VERSION,
        rag_loaded=info.currsize > 0,
        n_jobs=len(_JOBS),
    )


def __main__() -> None:
    """`python -m src.api` runs the server with uvicorn.

    Reads host + port from env (API_HOST, API_PORT). Default host is
    127.0.0.1 (loopback only); set API_HOST=0.0.0.0 explicitly when running
    in a container or behind a reverse proxy.
    """
    import os

    import uvicorn

    uvicorn.run(
        "src.api.app:app",
        host=os.environ.get("API_HOST", "127.0.0.1"),
        port=int(os.environ.get("API_PORT", "8000")),
        reload=False,
    )
