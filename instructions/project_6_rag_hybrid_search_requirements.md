# Project 6 — RAG Pipeline with Hybrid Search Over Internal Docs

## What You’re Building

A production-grade Retrieval-Augmented Generation system that:

- ingests a company’s internal documentation,
- indexes it with both dense vector search and sparse keyword search,
- retrieves the most relevant context for any question,
- generates grounded answers with inline source citations.

## Why This Project Lands Interviews

RAG is one of the most requested skills in AI engineering roles. The project is meant to go beyond a toy single-PDF demo by demonstrating hybrid retrieval, chunking strategy decisions, citation verification, and production-oriented RAG design.

---

## Tech Stack

| Component | Tool / Library |
|---|---|
| Language | Python 3.11+ |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | ChromaDB or Qdrant |
| Sparse Search | BM25 via `rank_bm25` |
| LLM | GPT-4o or Claude Sonnet |
| Chunking | LangChain text splitters |
| API | FastAPI |
| Containerization | Docker |

---

# Phase 1 — Build the Ingestion and Chunking Pipeline
**Days 1–3**

## 1. Build a multi-format document loader

Accept Markdown, text, HTML, and PDF files.

Normalize everything into clean plaintext with metadata:

- source file
- section heading
- page number

Store raw documents alongside processed versions so documents can be re-indexed without re-uploading.

## 2. Implement configurable chunking

Build three switchable chunking strategies:

1. fixed-size with overlap — baseline
2. recursive character splitting by section headers — structure-aware
3. semantic chunking that splits on topic boundaries using embedding similarity

Track which strategy each chunk used.

## 3. Generate and store embeddings

Embed every chunk using `text-embedding-3-small`.

Store in ChromaDB with metadata:

- source document
- chunk index
- section heading
- chunking strategy
- character count

Build the BM25 index in parallel over the same chunks.

Both indexes must stay in sync.

## 4. Add deduplication

Before inserting a chunk:

- compare it against existing chunks
- use cosine similarity
- if similarity is greater than `0.95`, flag and skip the duplicate

Purpose: prevent redundant content from wasting retrieval/context-window slots.

---

# Phase 2 — Build the Hybrid Retrieval Engine
**Days 3–6**

## 1. Implement dense retrieval

Query the vector store with the embedded user question.

Return the top-k chunks ranked by cosine similarity.

Start with:

`k = 10`

## 2. Implement sparse retrieval

Run the same query through BM25 over the chunk corpus.

Return top-k by BM25 score.

This is especially important for exact technical matches such as:

- function names
- config keys
- error codes
- specific terminology

## 3. Build the fusion layer

Implement Reciprocal Rank Fusion (RRF) to combine dense and sparse results into a single ranked list.

RRF should:

- assign scores based on rank position across both lists
- merge the result sets
- use configurable weighting

Example:

- `0.7` dense
- `0.3` sparse

The weighting should remain configurable per use case.

## 4. Add a reranker

After fusion:

- send the top 20 candidates through a cross-encoder reranker
- use a small model or LLM-as-judge
- score each chunk’s relevance to the actual question
- keep the top 5

---

# Phase 3 — Build the Generation and Citation Layer
**Days 6–9**

## 1. Design the grounded generation prompt

Construct a system prompt that instructs the LLM to:

- answer only from provided context
- cite specific chunks using bracketed references such as `[1]`, `[2]`
- explicitly state when the context does not contain enough information

Include retrieved chunks as numbered context blocks.

## 2. Implement citation verification

After generation:

- parse citations
- verify each citation
- check whether the cited chunk actually supports the attached claim
- send each citation-claim pair to an LLM-as-judge
- flag unsupported citations

## 3. Build the answer confidence scorer

Score each answer on:

- retrieval confidence
- citation coverage
- answer completeness

Return a composite confidence score alongside the answer.

## 4. Handle the “I don’t know” case gracefully

If retrieval confidence is below a threshold:

- do not hallucinate
- return a structured response explaining what was found
- explain what could not be found
- identify documents that may be worth checking manually

---

# Phase 4 — Build the Evaluation Framework
**Days 9–11**

## 1. Create a golden Q&A dataset

Write 50+ question-answer pairs by hand, each tied to specific sections of the document corpus.

Include:

- straightforward lookups
- multi-hop questions requiring information from two documents
- questions with no answer in the corpus
- ambiguous questions

## 2. Implement automated evaluation metrics

Measure:

- answer correctness — LLM-as-judge against golden answer
- faithfulness — whether claims are grounded in retrieved context
- retrieval relevance — whether the right chunks were retrieved
- citation accuracy — whether citations support claims

Run the full suite on every pipeline change.

## 3. Build a chunking strategy comparison

Run the same evaluation suite across all three chunking strategies.

Generate a comparison report showing which strategy wins on which metrics.

---

# Phase 5 — Expose as an API and Dashboard
**Days 11–13**

## 1. Build the FastAPI service

Implement:

### `POST /v1/ask`
Accepts a question and returns:

- answer
- citations
- confidence scores
- source metadata

### `GET /v1/documents`
Lists indexed documents.

### `POST /v1/ingest`
Accepts new documents for indexing.

Include OpenAPI documentation.

## 2. Build a simple query dashboard

Use Streamlit or React.

The UI should allow users to:

- ask questions
- see generated answers with clickable citations
- inspect retrieved chunks ranked by relevance
- inspect confidence scores by dimension
- compare hybrid vs. dense-only retrieval side by side

## 3. Containerize everything

Use Docker Compose with:

- API service
- ChromaDB
- frontend

Include a seed script that indexes a sample documentation corpus so reviewers can spin it up and test immediately.

---

# Phase 6 — Polish for Portfolio
**Days 13–14**

## 1. Record a demo walkthrough

Show:

- ingesting documents
- asking questions of varying difficulty
- citation verification catching a hallucination
- hybrid vs. dense-only comparison

Keep it under 4 minutes.

## 2. Write the case study

Frame the project around measurable results, for example:

> “I built a RAG system with hybrid search that achieves X% faithfulness and Y% citation accuracy on a 50-question eval suite.”

Lead with:

- benchmark numbers
- why hybrid beats dense-only for technical documentation
- chunking strategy comparison results

---

# Final Project Goal

The finished system should demonstrate:

- multi-format ingestion
- configurable chunking
- dense + BM25 hybrid retrieval
- RRF fusion
- reranking
- grounded generation
- inline citations
- citation verification
- confidence scoring
- graceful refusal when evidence is insufficient
- evaluation of retrieval and generation quality
- chunking strategy comparison
- FastAPI serving
- dashboard/UI
- Dockerized deployment
- portfolio-ready benchmark results
