"""Pydantic schemas for the REST API.

Keeping all request/response shapes in one place so the OpenAPI schema
stays clean and refactoring is mechanical.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---- RAG --------------------------------------------------------------------


class QueryRequest(BaseModel):
    """POST /api/query body."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=2000,
                          description="Natural-language question.")
    year_start: int | None = Field(None, ge=1900, le=2100)
    year_end: int | None = Field(None, ge=1900, le=2100)
    topic_ids: list[int] | None = Field(
        None, description="Restrict retrieval to these BERTopic topic IDs."
    )
    run_id: str | None = Field(
        None, description="Override the default run; if None, uses config default."
    )


class RetrievedPaperSchema(BaseModel):
    uid: str
    title: str | None
    abstract: str
    year: int | None
    authors: list[str]
    doi: str | None
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


class SynthesisSchema(BaseModel):
    answer_text: str
    used_mock: bool
    model_used: str | None
    input_tokens: int | None
    output_tokens: int | None


class QueryResponse(BaseModel):
    question: str
    retrieved: list[RetrievedPaperSchema]
    synthesis: SynthesisSchema
    filters_applied: dict
    timestamp: str


# ---- Pipeline ---------------------------------------------------------------


class PipelineRunRequest(BaseModel):
    """POST /api/pipeline/run body."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(..., description="Dataset preset key (see scripts/_common.py).")
    skip_bertopic: bool = False
    only_fast: bool = False


JobStatus = Literal["queued", "running", "done", "failed"]


class PipelineJob(BaseModel):
    job_id: str
    dataset: str
    status: JobStatus
    started_at: datetime
    finished_at: datetime | None = None
    run_id: str | None = None
    error: str | None = None
    log_tail: list[str] = Field(default_factory=list, description="Last lines of stdout.")


# ---- Meta -------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    rag_loaded: bool
    n_jobs: int


__all__ = [
    "QueryRequest", "QueryResponse",
    "RetrievedPaperSchema", "SynthesisSchema",
    "PipelineRunRequest", "PipelineJob", "JobStatus",
    "HealthResponse",
]
