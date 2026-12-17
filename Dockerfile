FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 is required by LightGBM at runtime on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN TMPDIR=/tmp pip install --no-cache-dir fastapi uvicorn numpy narwhals && \
    TMPDIR=/tmp pip install --no-cache-dir --no-deps "lightgbm>=4.5.0" && \
    rm -rf /tmp/*

COPY server.py .
COPY static/ ./static/
COPY model/*.txt model/app_reference.json model/metrics_summary.json ./model/
COPY data/processed/feature_spec.json ./data/processed/feature_spec.json
COPY reports/figures/ ./reports/figures/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
