FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VOICEGATE_HOST=0.0.0.0 \
    VOICEGATE_PORT=8765 \
    VOICEGATE_MODELS_DIR=/data/models

WORKDIR /app

# Install minimal runtime deps (bzip2 for model archive extraction, curl for healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    bzip2 \
    ca-certificates \
    curl \
    libatomic1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY server ./server

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[sherpa]"

RUN mkdir -p /data/models
VOLUME ["/data/models"]

EXPOSE 8765

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8765/health || exit 1

CMD ["voicegate"]
