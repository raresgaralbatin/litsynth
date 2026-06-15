"""Tests for src/api/app.py.

Uses FastAPI's TestClient. The RAG retriever is patched to a lightweight
stub so the tests don't load SPECTER. The pipeline subprocess is patched
to avoid running the actual pipeline.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.app import _JOBS, _JOBS_LOCK, app
from src.api.schemas import PipelineJob
from src.rag.retriever import CorpusPaper, RetrievedPaper
from src.rag.synthesizer import SynthesisResult


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def clear_jobs():
    """Each test starts with an empty job store."""
    with _JOBS_LOCK:
        _JOBS.clear()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_ok(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "version" in body
        assert body["n_jobs"] == 0

    def test_openapi_schema_available(self, client: TestClient) -> None:
        r = client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        # Spot-check that our endpoints are there
        assert "/api/query" in schema["paths"]
        assert "/api/pipeline/run" in schema["paths"]
        assert "/api/health" in schema["paths"]


# ---------------------------------------------------------------------------
# RAG /api/query
# ---------------------------------------------------------------------------


def _stub_retriever(retrieved_papers: list[RetrievedPaper]) -> MagicMock:
    """Mock HybridRetriever with a fixed retrieve() return."""
    mock = MagicMock()
    mock.retrieve.return_value = retrieved_papers
    return mock


def _stub_synthesizer(answer_text: str = "stub answer", mock: bool = True) -> MagicMock:
    """Mock Synthesizer with a fixed synthesize() return."""
    s = MagicMock()
    s.synthesize.return_value = SynthesisResult(
        answer_text=answer_text,
        used_mock=mock,
        model_used=None if mock else "claude-sonnet-4-5",
        input_tokens=None,
        output_tokens=None,
    )
    return s


class TestQuery:
    def test_query_returns_retrieved_and_synthesis(self, client: TestClient) -> None:
        paper = CorpusPaper(
            uid="doi:test/1",
            title="A flow study",
            abstract="Flow in virtual reality.",
            year=2022,
            authors=["Alice"],
            doi="test/1",
            bertopic_topic_id=0,
        )
        retrieved = [RetrievedPaper(paper=paper, rrf_score=0.5, bm25_rank=1, dense_rank=2)]

        with patch("src.api.app._retriever_for", return_value=_stub_retriever(retrieved)), \
             patch("src.api.app.Synthesizer", return_value=_stub_synthesizer("stub answer")):
            r = client.post("/api/query", json={
                "question": "What is flow in VR?",
                "year_start": 2020,
            })
        assert r.status_code == 200
        body = r.json()
        assert body["question"] == "What is flow in VR?"
        assert len(body["retrieved"]) == 1
        assert body["retrieved"][0]["uid"] == "doi:test/1"
        assert body["synthesis"]["answer_text"] == "stub answer"
        assert body["synthesis"]["used_mock"] is True
        assert body["filters_applied"]["year_start"] == 2020

    def test_query_validates_question_required(self, client: TestClient) -> None:
        r = client.post("/api/query", json={})
        assert r.status_code == 422

    def test_query_rejects_extra_fields(self, client: TestClient) -> None:
        r = client.post("/api/query", json={
            "question": "ok", "unknown_field": True,
        })
        assert r.status_code == 422

    def test_query_404_when_run_missing(self, client: TestClient) -> None:
        with patch(
            "src.api.app._retriever_for",
            side_effect=FileNotFoundError("Run not found"),
        ):
            r = client.post("/api/query", json={
                "question": "ok", "run_id": "nonexistent",
            })
        assert r.status_code == 404


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class TestPipelineRun:
    def test_pipeline_run_returns_202_with_job_id(self, client: TestClient) -> None:
        """We patch the subprocess runner so no real pipeline runs."""
        with patch("src.api.app._run_pipeline_subprocess"), \
             patch("threading.Thread"):
            r = client.post("/api/pipeline/run", json={"dataset": "flow"})
        assert r.status_code == 202
        body = r.json()
        assert "job_id" in body
        assert body["dataset"] == "flow"
        assert body["status"] in ("queued", "running")

    def test_pipeline_run_extra_fields_rejected(self, client: TestClient) -> None:
        r = client.post("/api/pipeline/run", json={
            "dataset": "flow", "magic_param": True,
        })
        assert r.status_code == 422


class TestPipelineJobs:
    def test_list_jobs_empty_initially(self, client: TestClient) -> None:
        r = client.get("/api/pipeline/jobs")
        assert r.status_code == 200
        assert r.json() == []

    def test_get_job_404_for_unknown_id(self, client: TestClient) -> None:
        r = client.get("/api/pipeline/jobs/nonexistent")
        assert r.status_code == 404

    def test_get_job_returns_stored_job(self, client: TestClient) -> None:
        job = PipelineJob(
            job_id="abc",
            dataset="flow",
            status="running",
            started_at=datetime.now(timezone.utc),
        )
        with _JOBS_LOCK:
            _JOBS["abc"] = job

        r = client.get("/api/pipeline/jobs/abc")
        assert r.status_code == 200
        body = r.json()
        assert body["job_id"] == "abc"
        assert body["dataset"] == "flow"
        assert body["status"] == "running"
