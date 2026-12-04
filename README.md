# Prod_RAG: Hybrid-Search RAG with Verified Citations

Prod_RAG answers questions over internal documentation and shows its evidence. Documents
in PDF, Markdown, HTML or plain text are chunked and indexed twice: dense vectors (local
`BAAI/bge-base-en-v1.5` in ChromaDB) and BM25. At query time the two result lists are
fused with weighted Reciprocal Rank Fusion and optionally reranked with a cross-encoder.
An optional corrective step grades the evidence and retries with a rewritten query. The
answer is generated as structured, cited claims, and each claim is checked by an LLM judge
against the chunk it cites. A confidence score combines retrieval relevance, citation
support and completeness. A FastAPI service and a minimal Next.js UI expose the pipeline,
and Docker Compose runs both. Every stage was measured on a frozen 50-case HotpotQA
benchmark (300 pipeline runs).

## Contents

- [Architecture](#architecture)
- [Retrieval pipeline](#retrieval-pipeline)
- [Corrective retrieval](#corrective-retrieval)
- [Grounded generation, citation verification and confidence](#grounded-generation-citation-verification-and-confidence)
- [Evaluation](#evaluation)
- [API and UI](#api-and-ui)
- [Setup](#setup)
- [Running](#running)
- [Demo flow (under 4 minutes)](#demo-flow-under-4-minutes)
- [Design decisions](#design-decisions)

## Architecture

```mermaid
flowchart TB
    subgraph Product["Product path"]
        direction TB
        Docs["Documents: upload or sample_corpus<br/>PDF · Markdown · HTML · TXT"]
        Ingest["Ingestion<br/>text + source · section path · page"]
        Chunk["Configurable chunking<br/>fixed · recursive · semantic + dedup"]
        BGE["Local BGE embeddings<br/>bge-base-en-v1.5"]
        Chroma[("ChromaDB<br/>dense index")]
        BM25[("BM25<br/>sparse index")]
        Dense["Dense retrieval"]
        Sparse["BM25 retrieval"]
        RRF["Weighted RRF<br/>dense 0.7 · sparse 0.3"]
        Rerank["Cross-encoder reranker<br/>(optional)"]
        CRAG["Corrective retrieval (optional)<br/>grade → rewrite → retrieve once"]
        Gen["Grounded generation<br/>GPT-6 Luna, OpenAI-compatible endpoint"]
        Verify["Citation verification<br/>LLM judge per claim–chunk pair"]
        Conf["Confidence scoring"]
        API["FastAPI · rag_chain/api"]
        UI["Next.js UI · frontend/"]

        Docs --> Ingest --> Chunk --> BGE --> Chroma --> Dense
        Chunk --> BM25 --> Sparse
        Dense --> RRF
        Sparse --> RRF
        RRF --> Rerank --> CRAG --> Gen --> Verify --> Conf --> API --> UI
    end

    subgraph Eval["Evaluation (separate indexes)"]
        direction TB
        HP["Frozen HotpotQA subset<br/>50 cases, pinned + verifiable"]
        EIdx[("Isolated eval indexes<br/>data/eval_indexes/strategy")]
        Runner["Runner calls the same answer_question()<br/>configs A/B/C/D × chunking"]
        Report["Gold-based metrics, LLM answer judge,<br/>failure categories, reports"]
        HP --> EIdx --> Runner --> Report
    end
```

The dense-only mode skips BM25 and RRF. Reranking and correction are switched per request.
The evaluation harness runs the same `answer_question()` against its own Chroma/BM25 paths
and collection, and it refuses to run if those paths resolve to the product index.

| Module (`rag_chain/`) | Role |
|---|---|
| `ingestion.py` | Load PDF/MD/HTML/TXT into text with source, section path and page metadata |
| `chunking.py` | `fixed`, `recursive` and `semantic` chunking; each chunk keeps its heading path |
| `vector_store.py`, `bm25_store.py` | Chroma (local BGE) and BM25 indexes, kept in sync, with near-duplicate removal |
| `hybrid_retriever.py`, `reranker.py` | `dense`, `hybrid` (weighted RRF) and `hybrid_rerank` (+ cross-encoder) |
| `corrective_retrieval.py` | Evidence grading and query rewriting |
| `generation.py`, `citation_verification.py`, `confidence.py` | Cited claims, per-citation judging, scoring |
| `pipeline.py` | `answer_question()`, which returns a JSON-serialisable result |
| `llm.py` | Single client for the configurable OpenAI-compatible LLM endpoint |
| `config.py` | Every model, top-k value, weight and threshold |
| `api/` | FastAPI service that wraps the pipeline |
| `evaluation/` | HotpotQA benchmark harness |
| `main.py` | CLI |

## Retrieval pipeline

| Stage | Setting |
|---|---|
| Supported formats | PDF (per-page, pymupdf4llm), Markdown, HTML (block-level extraction), TXT |
| Chunking | `CHUNK_SIZE` 800, `CHUNK_OVERLAP` 150. `semantic` splits at the top-10% sentence-window distance breaks |
| Deduplication | chunks with cosine > 0.95 to stored or same-batch chunks are skipped |
| Dense | BGE with its query instruction prefix, cosine, top 10 |
| Sparse | BM25Okapi, top 10. Zero-score hits are dropped before fusion |
| Fusion | weighted RRF, `score = Σ w / (60 + rank)`, dense 0.7 / sparse 0.3, top 20 |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` over the fused 20, keeps 5 |
| Final context | every mode passes at most 5 chunks to generation, so modes are compared at the same context budget |

## Corrective retrieval

An LLM grader judges whether the retrieved chunks answer the **original** question
(`adequate` / `partial` / `insufficient`, plus what is missing). If they don't, the query is
rewritten once, aimed at the missing information, and the full retrieval pipeline runs
again. The attempt with the better grade is kept; on a tie the original wins, so a rewrite
never replaces equally good evidence. Retries are capped at `MAX_CORRECTION_RETRIES = 1`.
If the grade is still `insufficient`, generation is skipped and the response explains what
is missing and which documents to check.

## Grounded generation, citation verification and confidence

- **Generation.** The model returns structured output: question parts, each holding atomic
  claims with `[n]` citations to context blocks, plus what is missing. The answer text is
  rendered from those claims in code, so every citation can be traced to a claim. Parts the
  context cannot answer are marked `not_answered`, never guessed.
- **Verification.** One judge call per (claim, cited chunk) pair returns `supported`,
  `partially_supported` or `not_supported`, with a reason. A claim takes the best verdict
  among its citations. Partial support from several chunks is not combined into full
  support. Invalid references and uncited claims are flagged.
- **Confidence.** The composite is a weighted mean (retrieval 0.3, citation support 0.4,
  completeness 0.3) over whichever components are available:
  - *retrieval*: sigmoid of the top chunk's cross-encoder score (not available without the reranker);
  - *citation support*: the share of claims supported (supported = 1, partial = 0.5);
  - *completeness*: the generator's own rating of how fully each question part is answered.

  This is a ranking heuristic, not a calibrated probability. The optional
  retrieval-confidence refusal gate is disabled for that reason.

## Evaluation

### Methodology

- **Benchmark:** 50 HotpotQA `dev_distractor` cases (40 bridge, 10 comparison), from a
  pinned dataset revision with seeded stratified sampling.
  `python -m evaluation verify-benchmark` reproduces the frozen file byte for byte.
- **Corpus:** the union of the cases' context paragraphs (500 Wikipedia titles), so every
  question is answered against all distractors. Each chunking strategy gets its own index,
  isolated from the production index.
- **No leakage:** only the question goes through `pipeline.answer_question`. Gold answers and
  supporting facts are used afterwards, for scoring.
- **Metrics:**
  - supporting-document and supporting-fact recall over the final 5 chunks;
  - LLM-judged correctness: an LLM judge compares the answer with the gold answer only, without context;
  - groundedness: claims supported, citation precision;
  - `grounded_correct`: LLM-judged correct, both gold documents retrieved, and every claim supported;
  - latency per stage and reported token usage;
  - 20+ failure categories per case.
- **Fair comparison:** every setting except the compared one is held fixed, and the report
  refuses to compare runs that differ in anything else.

### Results

Six runs × 50 cases = **300 completed pipeline runs, 0 pipeline errors.** A/B/C/D use
recursive chunking.

| Config | Supporting-doc recall | LLM-judged correctness | Grounded correct | Refusal rate | Latency p50 | Tokens / query |
|---|---|---|---|---|---|---|
| A: dense only | 0.90 | 0.74 | 0.56 | 0.12 | 5.3 s | 1,746 |
| B: hybrid (dense + BM25, RRF) | 0.86 | 0.66 | 0.44 | 0.12 | 5.1 s | 1,697 |
| C: hybrid + reranker | 0.87 | 0.64 | 0.54 | 0.14 | 5.3 s | 1,654 |
| D: hybrid + reranker + correction | **0.94** | **0.78** | 0.54 | **0.04** | 8.5 s | 3,047 |

Chunking, all with config C:

| Chunking | Supporting-doc recall | LLM-judged correctness |
|---|---|---|
| fixed | 0.85 | 0.68 |
| recursive | 0.87 | 0.64 |
| semantic | 0.87 | 0.68 |

### Findings

- **More retrieval stages did not automatically improve quality.** Dense-only outperformed
  the initial hybrid and reranked configurations on this benchmark, on both recall and
  LLM-judged correctness. Adding BM25 pushed gold evidence below the fusion cutoff in 11
  cases, and the reranker dropped gold chunks in 10.
- **Corrective retrieval scored best overall.** D recovered missing evidence in 7 cases, cut
  refusals from 14% to 4%, and reached the highest recall (0.94) and LLM-judged correctness (0.78).
  It costs about +60% median latency (8.5 s vs 5.3 s) and about 1.8× tokens, because
  grading and rewriting are extra LLM calls.
- **Chunking:** differences were 0–2 points of recall and at most 4 points of LLM-judged
  correctness. HotpotQA paragraphs are short (about 15% exceed the chunk size), so the three
  strategies rarely split text differently.
- **Statistical significance.** The C→D supporting-document recall improvement was
  statistically significant (p = 0.015); the other configuration and chunking differences
  were not statistically significant at n = 50.

Reproduce from `rag_chain/` with the LLM endpoint configured (results are written to the
git-ignored `evaluation/results/`):

```bash
python -m evaluation verify-benchmark
for s in fixed recursive semantic; do python -m evaluation build-index --chunking $s; done
python -m evaluation run --chunking recursive --configs A B C D --output-dir evaluation/results/abcd
```

See [rag_chain/evaluation/README.md](rag_chain/evaluation/README.md) for the full metric
definitions, failure categories and report commands.

## API and UI

The FastAPI service in `rag_chain/api/` only wraps existing functions:
`pipeline.answer_question`, `ingestion.load_document`, `chunking.chunk_documents` and
`vector_store.add_chunks`. The route handlers are thin, and the Pydantic models define the
contract. OpenAPI docs are at `http://localhost:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /v1/ask` | `{question, retrieval_mode: dense\|hybrid\|hybrid_rerank, correction}` → answer with `[n]` citations; status; ranked evidence (source, page/section, rerank score, text, cited, judge verdicts); citation verification; confidence components; correction metadata |
| `POST /v1/ingest` | multipart `file` + `chunking_strategy` → chunks created / indexed / duplicates skipped |
| `GET /v1/documents` | indexed documents with chunk counts, strategies, pages, sections |
| `GET /v1/chunks/{chunk_id}` | one stored chunk with metadata (citation inspection) |
| `GET /v1/config` | safe runtime settings: models, chunk sizes, top-k values, modes, strategies |
| `GET /health` | index counts and Chroma/BM25 sync, loaded models, LLM endpoint reachability (no LLM call) |

The API uses structured error responses and never exposes raw stack traces.

The UI (Next.js, one page) offers:

- upload with a chunking-strategy choice, and the list of indexed documents;
- asking a question, with a retrieval-mode selector and a corrective-retrieval toggle;
- clickable `[n]` citations that open the chunk text, source, page, section and judge verdicts;
- ranked evidence and confidence bars;
- a **Compare** button that runs dense-only and the selected hybrid mode side by side.

The browser only calls `/api/*`. A route handler forwards those calls to `BACKEND_URL`,
which is read at request time.

## Setup

Requires Python 3.11+, Node 22 (frontend), Docker with Compose (optional).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r rag_chain/requirements.txt
cp .env.example .env          # set the LLM endpoint settings
```

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | API key for the LLM endpoint |
| `LLM_BASE_URL` / `LLM_MODEL` | OpenAI-compatible endpoint URL and model name |
| `LLM_TIMEOUT_SECONDS` | per-request timeout, default 300 |
| `DOCKER_LLM_BASE_URL`, `BACKEND_PORT`, `FRONTEND_PORT`, `RAG_SEED_ON_START`, `RAG_MAX_UPLOAD_MB`, `CORS_ORIGINS` | optional settings for the web app and Docker (see `.env.example`) |

The embedding and reranker models are downloaded from Hugging Face on first use; there is
no embedding API. Each Chroma collection records its embedding model, and the code refuses
to open an index built with a different model.

**LLM endpoint.** Generation, evidence grading, query rewriting and citation verification
use a configurable OpenAI-compatible LLM endpoint. Model and endpoint settings are supplied
through environment variables. `python rag_chain/smoke_llm.py` checks the LLM stages
against the configured endpoint.

## Running

The LLM endpoint configured in `.env` must be reachable.

**Docker Compose (one command):**

```bash
docker compose up --build     # UI http://localhost:3000 · API docs http://localhost:8000/docs
```

- **Backend image:** CPU-only torch with both models included, running offline.
- **Secrets:** no secrets are baked into images; the LLM key is read from `.env` at start-up.
- **Persistent data:** the `rag-data` volume holds documents, Chroma and BM25 across restarts.
  `docker compose down -v` deletes it.
- **Sample corpus:** loaded automatically when the index is empty. To reseed explicitly:
  `docker compose exec backend python -m api.seed`.

**Local:**

```bash
cd rag_chain
python -m api.seed                              # load sample_corpus/ (idempotent)
uvicorn api.main:app --port 8000

cd frontend && npm install
BACKEND_URL=http://localhost:8000 npm run dev   # http://localhost:3000
```

**CLI** (from `rag_chain/`):

```bash
python main.py ingest path/to/doc.pdf --strategy semantic
python main.py reindex --strategy recursive
python main.py query                             # retrieval only, no LLM
python main.py ask --mode hybrid --no-correction --json "..."
```

**Sample corpus.** `sample_corpus/` holds four short documents for a fictional platform:
an onboarding guide (Markdown), a deployment guide (HTML), a two-page incident runbook
(PDF) and service limits (TXT). It is separate from the HotpotQA benchmark.

## Demo flow (under 4 minutes)

1. **Ingest** (~30 s). Open `http://localhost:3000`; the sample corpus is already listed
   (four documents, 12 chunks). Upload one file with `semantic` chunking and point out the
   chunks indexed and duplicates skipped.
2. **Simple question** (~25 s). *How long does staging access last before it must be
   renewed?* The answer is "90 days [1]", composite confidence is about 100%, and correction
   was not needed.
3. **Multi-source question** (~35 s). *During a SEV-1 incident, can I roll back a deployment,
   who has to approve it, and when is the postmortem due?* The answer combines the HTML
   deployment guide and page 2 of the PDF runbook, split into question parts.
4. **Citations and evidence** (~30 s). Click `[1]`. The side panel shows the source, section
   path, page, rerank score and chunk text. Then scroll to the ranked evidence and point out
   which chunks were cited.
5. **Citation verification** (~20 s). Show the per-claim verdicts (`supported` /
   `partially_supported` / `not_supported`), the judge's reason for each, and the
   claims-supported summary that feeds citation-support confidence.
6. **Insufficient evidence** (~25 s). *What is the company's parental leave policy?*
   Correction rewrites the query, the grader still finds no evidence, and the system refuses
   and says what is missing instead of answering.
7. **Dense vs hybrid** (~45 s). Re-ask question 3 and press **Compare dense vs hybrid +
   reranker**. Show the differences in ranking, top source and cited chunks, and that
   retrieval confidence exists only with the reranker. Close with the benchmark finding:
   dense-only was a strong baseline, and corrective retrieval scored best.

## Design decisions

- **One pipeline for serving and evaluation.** The API, CLI and evaluation framework call the same `answer_question()` pipeline, so benchmark results reflect the system that is actually served.

- **Local retrieval stack.** BGE embeddings and the cross-encoder reranker run locally, while ChromaDB and BM25 provide complementary dense and lexical retrieval without embedding API costs.

- **Rank fusion over score calibration.** Dense and BM25 scores are not directly comparable, so weighted reciprocal-rank fusion combines their rankings without requiring score normalization.

- **Controlled retrieval comparisons.** Every retrieval mode passes the same maximum of five chunks to generation, making dense, hybrid, reranked and corrective configurations directly comparable.

- **Bounded corrective retrieval.** Weak evidence can trigger one query rewrite and a second retrieval attempt. On the evaluation benchmark, this configuration achieved the strongest supporting-document recall while keeping correction explicitly optional.

- **Structured citation verification.** Answers are represented as claims with citations before rendering, which allows each claim-citation pair to be verified and included in the confidence score.
