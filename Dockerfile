FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY teardown ./teardown
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e ".[all]" \
    && pip install --no-cache-dir --no-deps "basic-pitch>=0.4"

# Bake every model into the image so the first song doesn't wait on ~800 MB of downloads
ENV TEARDOWN_CACHE=/models HF_HOME=/models/hf TORCH_HOME=/models/torch
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs_6s')" \
    && python -c "from teardown import tagging; tagging._load()" \
    && python -c "from teardown import piano; piano._ensure_checkpoint()"

ENV TEARDOWN_LIBRARY=/library PORT=8765
VOLUME ["/library"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://127.0.0.1:${PORT}/api/health || exit 1
CMD ["sh", "-c", "teardown serve --host 0.0.0.0 --port ${PORT} --library /library --no-open"]
