# syntax=docker/dockerfile:1.7
# Multi-stage build for the unified dashboard.
#
# Stage 1: install dependencies into a venv.
# Stage 2: copy the venv + source into a slim runtime; non-root user.
# Targets only the dashboard surface — running the pipeline itself in
# Docker would need the heavier ML deps (spaCy, scispacy, torch). For
# users who want that, see the README's Path R section and run locally.

ARG PYTHON_VERSION=3.12

# =============================================================================
# Stage 1 — builder
# =============================================================================
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# System deps needed to compile some Python wheels (sentence-transformers, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# Copy only the dependency manifest so the install layer caches well
COPY pyproject.toml ./
COPY src ./src

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --upgrade pip wheel \
    && pip install ".[rag,llm,api,mcp,cli]"

# =============================================================================
# Stage 2 — runtime
# =============================================================================
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Non-root user so bind-mounted data stays the host's
RUN groupadd --gid 1000 dashboard \
    && useradd --uid 1000 --gid dashboard --shell /bin/bash --create-home dashboard

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=dashboard:dashboard . /app

USER dashboard
EXPOSE 8501 8000

# Healthcheck targets the dashboard by default; override for other modes.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health').read()" \
        || exit 1

# The image's entrypoint is the unified CLI — so you can run any subcommand
# at container start: `dashboard`, `api`, `mcp`, `pipeline run`, `ask`, etc.
# Default to launching the dashboard.
ENTRYPOINT ["research-synthesis"]
CMD ["dashboard", "--port", "8501"]
