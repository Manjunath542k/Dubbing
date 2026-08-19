# =============================================================================
# Dockerfile — Automatic Multilingual Video Dubbing Pipeline
#
# Base image includes CUDA runtime; the container will still work on
# CPU-only hosts (all pipeline stages auto-fallback to CPU).
# =============================================================================

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# --- System dependencies ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip \
    ffmpeg \
    rubberband-cli \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /app

# --- Python dependencies (leverage layer caching) ---
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements.txt

# --- Application code ---
COPY . .

RUN mkdir -p workspace models

# HF_TOKEN must be provided at `docker run` time for pyannote diarization:
#   docker run -e HF_TOKEN=hf_xxx ... 
ENV HF_TOKEN=""

ENTRYPOINT ["python", "main.py"]
CMD ["--config", "config/config.yaml"]
