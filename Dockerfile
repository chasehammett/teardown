FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY teardown ./teardown
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e ".[all]" \
    && pip install --no-cache-dir --no-deps "basic-pitch>=0.4"

ENV TEARDOWN_LIBRARY=/library
VOLUME ["/library"]
EXPOSE 8765
CMD ["teardown", "serve", "--host", "0.0.0.0", "--port", "8765", "--library", "/library", "--no-open"]
