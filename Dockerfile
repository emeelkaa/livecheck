# LiveCheck service image: CPU only, ONNX Runtime + OpenCV, no PyTorch.
#   docker build -t livecheck .
#   docker run --rm -p 8000:8000 livecheck

# ---- Stage 1: download the three models and verify their checksums
FROM python:3.12-slim AS models
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY scripts/download_models.sh scripts/
RUN bash scripts/download_models.sh

# ---- Stage 2: the service (no curl, no build tools)
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LIVECHECK_MODELS_DIR=/app/models
WORKDIR /app

# Pinned dependencies first, so this layer is cached when only the code changes
COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

# The livecheck package itself (its dependencies are already installed above)
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-deps .

COPY service/ service/
COPY --from=models /build/models/ models/

# Run as a normal user, not root
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
