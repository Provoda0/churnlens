# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the CPU-only PyTorch wheel first; it keeps the image small and avoids CUDA.
COPY requirements.txt ./
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 appuser

# Only runtime files are copied: the app needs code, static assets and exported artifacts.
COPY --chown=appuser:appuser churnlens ./churnlens
COPY --chown=appuser:appuser web ./web
COPY --chown=appuser:appuser artifacts ./artifacts
COPY --chown=appuser:appuser data/sample_batch.csv ./data/sample_batch.csv

USER appuser

ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["sh", "-c", "uvicorn churnlens.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
