# syntax=docker/dockerfile:1
# ==============================================================================
# Stage 1: Build wheel and isolated virtual environment
# ==============================================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

RUN pip install --upgrade pip hatchling && \
    pip install ".[router-onnx]"

# ==============================================================================
# Stage 2: Minimal non-root production runtime
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    RAYON_NUM_THREADS=2 \
    PATH="/opt/venv/bin:$PATH" \
    PRIVOID_CONFIG="/app/privoid.yaml"

RUN groupadd --gid 10001 privoid && \
    useradd --uid 10001 --gid privoid --create-home --shell /usr/sbin/nologin privoid && \
    mkdir -p /app /models && \
    chown -R privoid:privoid /app /models

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=privoid:privoid privoid.example.yaml /app/privoid.example.yaml
COPY --chown=privoid:privoid scripts/ /app/scripts/

USER privoid

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["privoid-gateway"]
