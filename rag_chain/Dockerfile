# Backend: FastAPI around the existing RAG pipeline. Build context = repository root.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache TOKENIZERS_PARALLELISM=false

WORKDIR /app/rag_chain

# CPU-only torch keeps the image far smaller than the default CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY rag_chain/requirements.txt .
RUN pip install -r requirements.txt

# Bake the local embedding + reranker models into the image (names come from config.py),
# then run fully offline: no Hugging Face access at runtime.
COPY rag_chain/config.py .
RUN python -c "import config; from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer(config.EMBEDDING_MODEL); CrossEncoder(config.RERANKER_MODEL)" \
 && chmod -R a+rX /opt/hf-cache
ENV HF_HUB_OFFLINE=1

COPY rag_chain/ /app/rag_chain/
COPY sample_corpus/ /app/sample_corpus/

# Everything mutable (raw/processed docs, Chroma, BM25) lives under data/ -> one volume.
ENV RAG_CHROMA_DIR=/app/rag_chain/data/index/chroma_db \
    RAG_BM25_PATH=/app/rag_chain/data/index/bm25_index.pkl
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/rag_chain/data/index && chown -R app:app /app/rag_chain/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
