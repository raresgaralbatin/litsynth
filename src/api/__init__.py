"""FastAPI app exposing the project's primitives over HTTP.

Endpoints:
  POST /api/query                  — RAG: hybrid retrieval + cited synthesis
  POST /api/pipeline/run           — kick off a pipeline run (async job)
  GET  /api/pipeline/jobs/{job_id} — poll job status

Plus the standard FastAPI auto-generated:
  GET  /docs                       — Swagger UI
  GET  /redoc                      — ReDoc
  GET  /openapi.json               — machine-readable schema

Launch with:
    uvicorn src.api.app:app --reload
or:
    python -m src.api
"""

from src.api.app import app

__all__ = ["app"]
