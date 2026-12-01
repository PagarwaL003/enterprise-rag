# syntax=docker/dockerfile:1
# API image: Python deps + the three ONNX models baked in (no downloads at startup, runs offline).
# The LLM is NOT in this image - it is served by Ollama (its own container or the host).

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Dependencies first so code edits don't invalidate this layer.
COPY pyproject.toml README.md ./
RUN mkdir -p src/enterprise_rag && touch src/enterprise_rag/__init__.py && pip install -e . && rm -rf src
COPY src ./src
RUN pip install --no-deps -e .
ENV RAG_MODEL_CACHE_DIR=/models
RUN python -c "from enterprise_rag.config import Settings; from enterprise_rag.retrieval.models import Models; \
m = Models(Settings()); m.dense, m.sparse, m.reranker; print('models baked, dim', m.dense_dim)"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /models /models
COPY --from=build /app/src ./src
COPY config ./config
COPY scripts ./scripts
COPY eval ./eval
# /app/data holds the manifest + audit log; a named volume mounted here inherits this ownership.
RUN mkdir -p /app/data && chown app:app /app/data
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 \
    RAG_MODEL_CACHE_DIR=/models HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
# One worker: models are loaded per process (~0.5 GB) and the GPU behind Ollama is the
# bottleneck anyway. Scale out with more containers (state is in Redis/Qdrant), not workers.
CMD ["uvicorn", "enterprise_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
