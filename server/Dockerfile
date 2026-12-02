# NeuroRoute demo API for Hugging Face Spaces (Docker SDK, free CPU: 2 vCPU / 16 GB).
# Build context = repository root:  docker build -f server/Dockerfile -t neuroroute-api .
# stage 1: official Ollama build; pull the two local models, drop the GPU libraries (CPU-only host)
FROM ollama/ollama:0.32.14 AS ollama
ENV OLLAMA_MODELS=/opt/ollama-models
RUN ollama serve & sleep 5 && ollama pull qwen3:0.6b && ollama pull nomic-embed-text \
    && rm -rf /usr/lib/ollama/cuda_* /usr/lib/ollama/mlx_* /usr/lib/ollama/vulkan

# stage 2: same Ubuntu release as the Ollama image, plus Python
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
COPY --from=ollama /opt/ollama-models /opt/ollama-models
ENV OLLAMA_MODELS=/opt/ollama-models OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=30m

WORKDIR /app
COPY server/requirements.txt server/requirements.txt
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r server/requirements.txt

COPY config.yaml ./
COPY neuroroute neuroroute
COPY server server
RUN mkdir -p data && cp server/assets/* data/ && chmod -R a+rwX /app

# Spaces run the container as uid 1000; GROQ_API_KEY comes from the Space's secrets
USER 1000
ENV HOME=/tmp
EXPOSE 7860
ENTRYPOINT []
CMD ["sh", "server/start.sh"]
