# syntax=docker/dockerfile:1.7
# ChordScribe images (ADR-049). Targets:
#   cpu         API + orchestrating/CPU workers, no torch (~1.9 GB: numba/scipy/music21). DEFAULT (last stage), used
#               by Hugging Face Spaces and the NAS api/worker services.
#   cpu-models  + Demucs/CREPE on CPU-only torch: the NAS cpu_fallback worker (ADR-015).
#   gpu         + Demucs/CREPE on CUDA 12.8 torch (RTX 50xx / sm_120): the desktop gpu worker.
#
#   docker build -t chordscribe:cpu .
#   docker build --target gpu -t chordscribe:gpu .
#   docker run --rm -p 8000:8000 chordscribe:cpu          # http://localhost:8000

# ---- dashboard (React + TS) ---------------------------------------------------------------
FROM node:24-slim AS dashboard
WORKDIR /dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

# ---- Python base: locked dependencies, no project code yet (layer cache) --------------------
FROM python:3.12-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    XDG_CACHE_HOME=/models
RUN useradd --uid 1000 --create-home app && mkdir -p /data /models && chown app:app /data /models
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# ---- runtime: project code + annotations (never audio) + dashboard --------------------------
FROM base AS runtime
LABEL org.opencontainers.image.source=https://github.com/goagain/ChordScribe
LABEL org.opencontainers.image.licenses=MIT
COPY chordscribe ./chordscribe
COPY data/annotations ./data/annotations
COPY data/evals/baseline.json data/evals/gate.toml data/evals/ci.toml data/evals/agent_heuristic.toml ./data/evals/
COPY deploy/config ./deploy/config
RUN uv sync --frozen --no-dev
COPY --from=dashboard /dashboard/dist ./dashboard/dist
# COPY keeps the checkout's file modes; a 0600 checkout (Portainer) is unreadable to uid 1000.
RUN chmod -R a+rX /app
ENV CHORDSCRIBE_STORAGE_ROOT=/data \
    CHORDSCRIBE_CACHE_DIR=/data/cache \
    CHORDSCRIBE_EVAL_HISTORY=/data/evals/history.sqlite \
    PORT=8000
EXPOSE 8000
# Workers override this (compose: healthcheck disable) since they serve no HTTP.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn chordscribe.api.app:app --host 0.0.0.0 --port ${PORT}"]

# ---- cpu-models: Demucs/CREPE with CPU-only torch (the lock pins cu128 wheels, ~3 GB of CUDA
# libraries a CPU box never uses, so torch/torchaudio come from the CPU index instead) --------
FROM runtime AS cpu-models
RUN uv sync --frozen --no-dev --extra separation --extra crepe \
        --no-install-package torch --no-install-package torchaudio \
 && uv pip install --python /opt/venv/bin/python \
        --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
ENV CHORDSCRIBE_DEVICE=cpu
USER app

# ---- gpu: CUDA torch exactly as locked (needs the NVIDIA container toolkit on the host) -----
FROM runtime AS gpu
RUN uv sync --frozen --no-dev --extra separation --extra crepe
ENV CHORDSCRIBE_DEVICE=cuda
USER app

# ---- cpu (default): light pipeline, inline queue -> one container is a working demo ---------
FROM runtime AS cpu
ENV CHORDSCRIBE_DEVICE=cpu \
    CHORDSCRIBE_CONFIG=/app/deploy/config/light.toml
USER app
