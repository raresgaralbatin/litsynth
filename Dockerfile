# syntax=docker/dockerfile:1.7
# litsynth container: the locked environment plus the code and configuration.
# The data stays on the host and is mounted at /app/data (see docker-compose.yml).
#
#   docker build -t litsynth .
#   docker run --rm -v "$PWD/data:/app/data" litsynth datasets
#   docker run --rm -p 8501:8501 -v "$PWD/data:/app/data" litsynth dashboard
#
# Linux uses CPU-only PyTorch wheels. The image runs every CLI command. The
# reported run ids were produced on macOS arm64: floating-point results from
# stochastic models (UMAP, LDA) can differ slightly on another platform.

ARG PYTHON_VERSION=3.12

# -----------------------------------------------------------------------------
# Builder: compile the locked environment into /opt/venv.
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

# The extra index serves CPU builds of torch/torchvision: pip prefers the local
# version "2.x.y+cpu" over the CUDA wheel from PyPI.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

# gensim is pinned to a git commit (NumPy 2 support) and is built from source,
# which needs git and a C compiler.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# Dependencies first, so editing the code does not invalidate this layer.
COPY requirements/lock.txt /tmp/lock.txt
RUN pip install --upgrade pip wheel && pip install -r /tmp/lock.txt

# Editable install at the same path the runtime stage uses: litsynth finds
# config/ and data/ relative to its source tree (src/litsynth/paths.py).
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps -e .

# -----------------------------------------------------------------------------
# Runtime: the venv, the code and the configuration; no compilers.
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    LITSYNTH_ROOT=/app \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true

# libgomp1: the OpenMP runtime, which some compiled wheels load from the system.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user with uid 1000, so files written to the mounted data/ belong to
# the (usual) host user. The Hugging Face cache lives in its home directory.
RUN groupadd --gid 1000 litsynth \
    && useradd --uid 1000 --gid litsynth --create-home --shell /bin/bash litsynth

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=litsynth:litsynth pyproject.toml README.md LICENSE ./
COPY --chown=litsynth:litsynth src ./src
COPY --chown=litsynth:litsynth config ./config
COPY --chown=litsynth:litsynth .streamlit ./.streamlit
RUN mkdir -p /app/data /home/litsynth/.cache/huggingface \
    && chown -R litsynth:litsynth /app/data /home/litsynth/.cache

USER litsynth
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

ENTRYPOINT ["litsynth"]
CMD ["dashboard"]
