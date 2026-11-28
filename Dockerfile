# DocuMentor live demo: FastAPI (/api) and Streamlit (/) behind nginx on port 8080.
# The bge-m3 weights, the tiktoken encoding and the search index are baked in, so the container
# downloads nothing when it starts. The build fails if retrieval doesn't match the evaluated numbers.
FROM python:3.12-slim-trixie

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PYTHONPATH=/app/src

RUN apt-get update \
 && apt-get install -y --no-install-recommends nginx \
 && rm -rf /var/lib/apt/lists/*

# CPU-only torch first, so sentence-transformers doesn't pull the CUDA build (several GB).
COPY requirements-deploy.txt /tmp/
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 \
 && pip install -r /tmp/requirements-deploy.txt

# The embedding model at the commit that built the index (config: embedding.revision).
ARG BGE_M3_REVISION=5617a9f61b028005a4858fdac845db406aefb181
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', revision='${BGE_M3_REVISION}', allow_patterns=['*.json', 'pytorch_model.bin', 'sentencepiece.bpe.model'], ignore_patterns=['onnx/*'])" \
 && python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY config ./config
COPY src ./src
COPY .streamlit ./.streamlit
COPY eval/mini_golden.jsonl ./eval/mini_golden.jsonl
COPY deploy/index/qdrant ./data/qdrant
COPY deploy/index/bm25 ./data/bm25
COPY deploy/index/language_vocab.json ./data/language_vocab.json
COPY deploy/index/manifest.json ./data/index_export.json
COPY deploy/nginx.conf deploy/start.sh ./deploy/

# 30 golden questions through the pinned model and the exported index, no LLM call.
RUN python -m documentor.api.selfcheck && rm -f data/qdrant/.lock

ARG GIT_SHA=dev
ENV GIT_SHA=${GIT_SHA}
EXPOSE 8080
CMD ["/app/deploy/start.sh"]
