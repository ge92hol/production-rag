# Production RAG with Hybrid Search

A Retrieval-Augmented Generation pipeline over internal documents. It combines dense vector search with BM25 keyword search, reranks the results with a cross-encoder, and generates grounded answers with inline citations that are then checked against their sources.

## Features

- **Multi-format ingestion**: PDF, Markdown, HTML and plain text, normalised to text with metadata (source, section heading, page).
- **Chunking strategies**: `fixed`, `recursive` and `semantic`, with near-duplicate removal.
- **Hybrid retrieval**: ChromaDB (local `BAAI/bge-base-en-v1.5` embeddings) plus BM25, fused with weighted Reciprocal Rank Fusion.
- **Reranking**: cross-encoder `ms-marco-MiniLM-L-6-v2`.
- **Corrective retrieval**: an LLM grades the evidence and, if it is weak, rewrites the query and retrieves once more.
- **Grounded generation**: answers carry inline citations, or the pipeline reports insufficient evidence.
- **Citation verification**: an LLM judge checks each claim against the chunk it cites.
- **Confidence scoring**: a composite of retrieval relevance, citation support and completeness.

## Architecture

```
ingest ─► chunk ─► embed ─► Chroma ─┐
                    └─► BM25 ───────┤
                                    ▼
question ─► dense + sparse ─► RRF fusion ─► rerank ─► evidence grading
                                                        │ (weak → rewrite & retry once)
                                                        ▼
                         grounded generation ─► citation verification ─► confidence
```

| Module | Role |
|---|---|
| `ingestion.py` | Load and normalise documents into `data/processed` |
| `chunking.py` | Chunking strategies |
| `vector_store.py` / `bm25_store.py` | Dense and sparse indexes |
| `hybrid_retriever.py`, `reranker.py` | Fusion and reranking (`dense`, `hybrid`, `hybrid_rerank`) |
| `corrective_retrieval.py` | Evidence grading and query rewriting |
| `generation.py`, `citation_verification.py`, `confidence.py` | Answering, verification, scoring |
| `pipeline.py` | End-to-end `answer_question` |
| `config.py` | All tunable settings (models, top-k, weights, thresholds) |
| `main.py` | CLI |

## Installation

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r rag_chain/requirements.txt
```

The embedding model (`BAAI/bge-base-en-v1.5`, 768 dimensions, run locally with
SentenceTransformers; no API key or cost) and the cross-encoder reranker are downloaded
from Hugging Face the first time they are used. The same local model embeds documents,
queries (with BGE's retrieval instruction prefix) and semantic-chunking sentences.
Each Chroma collection records its embedding model; opening one built with a different
model (e.g. an older Gemini index) raises an error, so rebuild it with `python main.py reindex`.

## Environment variables

Copy `.env.example` to `.env` in the project root and fill it in:

| Variable | Description |
|---|---|
| `LLM_API_KEY` | Client key for the local gateway (also its LiteLLM master key); required for chat |
| `LLM_BASE_URL` | OpenAI-compatible endpoint; default `http://127.0.0.1:4100/v1` |
| `LLM_MODEL` | Shared chat-model alias; default `prod-rag-llm` |
| `LLM_TIMEOUT_SECONDS` | Per-request timeout; default `300` seconds |

Evidence grading, query rewriting, generation, and citation verification all use
one cached `ChatOpenAI` helper in `rag_chain/llm.py`. Structured responses use native
function/tool calling and are validated as Pydantic objects. The client uses Chat
Completions, has zero automatic retries, and has no provider/model fallback.
The optional shared client rate limit is disabled by default.

### Local LLM gateway

Prod_RAG runs its own gateway from `gateway/` and depends on no other project:

```
RAG app → LiteLLM 127.0.0.1:4100/v1 (alias prod-rag-llm)
        → OMP auth-gateway 127.0.0.1:4110/v1 → OMP auth-broker 127.0.0.1:8865
        → openai-codex/gpt-6-luna (GPT-6 Luna)
```

`gateway/litellm_config.yaml` is the only place that names the upstream model. On
start, `gateway/preflight.py` checks that this exact ID is in the live OMP catalog
and refuses to route otherwise. The gateway reuses the locally installed OMP binary
and its existing credential store; ports can be overridden with
`PROD_RAG_LITELLM_PORT`, `PROD_RAG_OMP_PORT` and `PROD_RAG_BROKER_PORT`.

```bash
# one-time setup
python -m venv gateway/.venv
gateway/.venv/bin/pip install -r gateway/requirements.txt

gateway/gateway.sh start    # broker + OMP gateway + LiteLLM, then catalog preflight
gateway/gateway.sh status
gateway/gateway.sh stop     # stops only the processes this script started
```

Logs are written to `gateway/logs/` and PID files to `gateway/run/` (both ignored).

With the gateway running, `python rag_chain/smoke_llm.py` (from the repository root)
makes six LLM calls covering connectivity, structured output, grading, rewriting,
generation with citations, and supported/contradicted citation checks on synthetic
evidence, with no retrieval, embedding calls, reindexing, or full evaluation.

## Usage

Run the commands from the `rag_chain/` directory:

```bash
cd rag_chain

# Ingest a document (pdf, md, html, txt)
python main.py ingest path/to/document.pdf --strategy semantic

# Rebuild both indexes from the processed documents
python main.py reindex --strategy recursive

# Inspect retrieval only (no LLM calls)
python main.py query

# Grounded answer with citations
python main.py ask "How do I request access to the staging environment?"
python main.py ask --mode hybrid --no-correction --json "..."
```

## Evaluation

`rag_chain/evaluation/` benchmarks the pipeline on a frozen 50-case HotpotQA subset.
It uses isolated per-chunking-strategy indexes and gold-based retrieval, answer, citation
and latency metrics, and compares A/B/C/D and chunking strategies. See
[rag_chain/evaluation/README.md](rag_chain/evaluation/README.md).

Indexes and processed data are written locally (`rag_chain/chroma_db/`, `rag_chain/bm25_index.pkl`, `rag_chain/data/`) and are not committed.
