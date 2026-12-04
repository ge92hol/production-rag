"""Service functions behind the API. They only orchestrate existing pipeline code:

  ingest  -> ingestion.load_document -> chunking.chunk_documents -> vector_store.add_chunks
  ask     -> pipeline.answer_question (retrieval, correction, generation, verification, confidence)
  browse  -> the existing Chroma collection (chunks, metadata) and BM25 corpus

No retrieval, chunking or generation logic lives here.
"""
import logging
import os
import re
import socket
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import config
from bm25_store import get_bm25_index
from chunking import chunk_documents
from hybrid_retriever import RETRIEVAL_MODES
from reranker import get_reranker
from vector_store import add_chunks, get_chroma_collection, get_embedding_model

from api import errors

logger = logging.getLogger(__name__)

CHUNKING_STRATEGIES = ("fixed", "recursive", "semantic")
SUPPORTED_EXTENSIONS = {".pdf": "pdf", ".md": "markdown", ".markdown": "markdown",
                        ".txt": "text", ".html": "html", ".htm": "html"}
MAX_UPLOAD_MB = int(os.getenv("RAG_MAX_UPLOAD_MB", "20"))
SAMPLE_CORPUS_DIR = Path(os.getenv("RAG_SAMPLE_CORPUS_DIR")
                         or config.BASE_DIR.parent / "sample_corpus")

# Ingestion rewrites the BM25 pickle and appends to Chroma: one writer at a time.
_index_lock = threading.Lock()


# ---------------------------------------------------------------- index state

def _collection():
    try:
        return get_chroma_collection()
    except RuntimeError as exc:  # collection built with another embedding model
        raise errors.IndexNotReady(str(exc)) from exc


def index_counts():
    chroma = _collection().count()
    bm25_chunks, _ = get_bm25_index()
    return chroma, len(bm25_chunks)


def require_index():
    chroma, _ = index_counts()
    if chroma == 0:
        raise errors.IndexNotReady(
            "The index is empty. Ingest documents (POST /v1/ingest) or load the sample corpus "
            "(python -m api.seed) first.")


def _int_or_none(value):
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _str_or_none(value):
    return value if isinstance(value, str) and value else None


# ---------------------------------------------------------------- ingestion

def safe_filename(filename):
    name = Path(filename or "").name
    stem, ext = os.path.splitext(name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return f"{stem or 'document'}{ext.lower()}"


def check_extension(filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise errors.UnsupportedFileType(
            f"Unsupported file type {ext or '(none)'!r}. Supported: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS)))
    return ext


def ingest_path(path, strategy):
    """Load, chunk and index one file with the existing Phase 1 functions."""
    from ingestion import load_document  # pymupdf import is heavy; load on first ingest

    path = Path(path)
    ext = check_extension(path.name)
    if strategy not in CHUNKING_STRATEGIES:
        raise errors.InvalidInput(f"Unknown chunking strategy {strategy!r}.")

    with _index_lock:
        try:
            documents = load_document(path)
        except Exception as exc:
            logger.exception("loading %s failed", path.name)
            raise errors.IngestionFailed(
                f"Could not parse {path.name}: {type(exc).__name__}.") from exc
        if not documents:
            raise errors.IngestionFailed(f"{path.name} contains no extractable text.")

        embedding_model = get_embedding_model()
        try:
            chunks = chunk_documents(documents, strategy, embedding_model,
                                     config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            indexed = add_chunks(chunks)
        except errors.ServiceError:
            raise
        except RuntimeError as exc:
            raise errors.IndexNotReady(str(exc)) from exc
        except Exception as exc:
            logger.exception("indexing %s failed", path.name)
            raise errors.IndexWriteError(f"Indexing {path.name} failed: {type(exc).__name__}.") from exc

    return {
        "status": "indexed" if indexed else "no_new_chunks",
        "source_document": documents[0].metadata["source_document"],
        "file_type": SUPPORTED_EXTENSIONS[ext],
        "chunking_strategy": strategy,
        "sections_loaded": len(documents),
        "chunks_created": len(chunks),
        "chunks_indexed": indexed,
        "duplicates_skipped": len(chunks) - indexed,
    }


def ingest_upload(filename, fileobj, strategy):
    """Persist an upload under its sanitised name, then reuse ingest_path."""
    name = safe_filename(filename)
    check_extension(name)
    limit = MAX_UPLOAD_MB * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        size = 0
        with open(path, "wb") as out:
            while chunk := fileobj.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise errors.PayloadTooLarge(f"File exceeds {MAX_UPLOAD_MB} MB.")
                out.write(chunk)
        if size == 0:
            raise errors.InvalidInput("The uploaded file is empty.")
        return ingest_path(path, strategy)


def seed_sample_corpus(strategy="recursive", corpus_dir=SAMPLE_CORPUS_DIR):
    files = sorted(p for p in Path(corpus_dir).iterdir()
                   if p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.stem.lower() == "readme")
    if not files:
        raise errors.NotFound(f"No sample documents found in {corpus_dir}.")
    return [ingest_path(path, strategy) for path in files]


# ---------------------------------------------------------------- browsing

def list_documents():
    collection = _collection()
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    grouped = defaultdict(lambda: {"chunks": 0, "strategies": set(), "pages": set(), "sections": {}})
    for metadata in metadatas:
        entry = grouped[metadata.get("source_document") or "unknown"]
        entry["chunks"] += 1
        if metadata.get("chunking_strategy"):
            entry["strategies"].add(metadata["chunking_strategy"])
        page = _int_or_none(metadata.get("page_number"))
        if page is not None:
            entry["pages"].add(page)
        if metadata.get("section_heading"):
            entry["sections"].setdefault(metadata["section_heading"], None)  # keeps first-seen order

    documents = [{
        "source_document": name,
        "chunk_count": entry["chunks"],
        "chunking_strategies": sorted(entry["strategies"]),
        "pages": sorted(entry["pages"]),
        "section_count": len(entry["sections"]),
        "sections": list(entry["sections"])[:25],
    } for name, entry in sorted(grouped.items())]
    return {"total_documents": len(documents), "total_chunks": len(metadatas), "documents": documents}


def get_chunk(chunk_id):
    result = _collection().get(ids=[chunk_id], include=["documents", "metadatas"])
    if not result["ids"]:
        raise errors.NotFound(f"No chunk with id {chunk_id!r}.")
    metadata = result["metadatas"][0] or {}
    return {
        "chunk_id": result["ids"][0],
        "source_document": _str_or_none(metadata.get("source_document")),
        "section_heading": _str_or_none(metadata.get("section_heading")),
        "page_number": _int_or_none(metadata.get("page_number")),
        "chunk_index": _int_or_none(metadata.get("chunk_index")),
        "chunking_strategy": _str_or_none(metadata.get("chunking_strategy")),
        "character_count": _int_or_none(metadata.get("character_count")),
        "text": result["documents"][0],
    }


def chunk_texts(chunk_ids):
    ids = [i for i in chunk_ids if i]
    if not ids:
        return {}
    result = _collection().get(ids=ids, include=["documents"])
    return dict(zip(result["ids"], result["documents"]))


# ---------------------------------------------------------------- question answering

def _run_pipeline(question, retrieval_mode, correction):
    import openai
    from langchain_core.exceptions import OutputParserException
    from pydantic import ValidationError
    from pipeline import answer_question

    try:
        return answer_question(question, retrieval_mode=retrieval_mode, correction=correction)
    except (openai.APIConnectionError, openai.AuthenticationError, openai.PermissionDeniedError,
            openai.RateLimitError) as exc:  # APITimeoutError is an APIConnectionError
        logger.warning("LLM gateway unavailable: %s", type(exc).__name__)
        raise errors.LLMUnavailable(
            f"The LLM gateway is unavailable ({type(exc).__name__}). Check that the gateway is "
            "running and LLM_API_KEY / LLM_BASE_URL are correct.") from exc
    except (openai.APIStatusError, OutputParserException, ValidationError) as exc:
        # ValidationError: tool-call arguments that do not fit the structured-output schema.
        logger.warning("LLM call failed: %s", type(exc).__name__)
        raise errors.LLMError(f"The LLM returned an error ({type(exc).__name__}).") from exc
    except ValueError as exc:
        if "LLM_API_KEY" in str(exc) or "LLM_BASE_URL" in str(exc):
            raise errors.LLMUnavailable(f"LLM is not configured: {exc}") from exc
        logger.exception("pipeline failed")
        raise errors.PipelineError("Retrieval or generation failed.") from exc
    except RuntimeError as exc:
        if "embedding model" in str(exc):
            raise errors.IndexNotReady(str(exc)) from exc
        logger.exception("pipeline failed")
        raise errors.PipelineError("Retrieval or generation failed.") from exc
    except Exception as exc:
        logger.exception("pipeline failed")
        raise errors.PipelineError("Retrieval or generation failed.") from exc


def build_evidence(result):
    """Retrieved chunks in rank order, with their text, citation use and judge verdicts."""
    sources = result["sources"]
    texts = chunk_texts([s["chunk_id"] for s in sources])
    cited = {ref for part in result["parts"] for claim in part["claims"] for ref in claim["citations"]}

    verdicts = defaultdict(list)
    for claim in (result["verification"] or {}).get("claims", []):
        for citation in claim["citations"]:
            verdicts[citation["ref"]].append({"statement": claim["statement"],
                                              "verdict": citation["verdict"],
                                              "reason": citation["reason"]})

    return [{
        "rank": source["ref"],
        "ref": source["ref"],
        "chunk_id": source["chunk_id"],
        "source_document": source["source_document"],
        "section_heading": source["section_heading"],
        "page_number": _int_or_none(source["page_number"]),
        "chunk_index": _int_or_none(source["chunk_index"]),
        "chunking_strategy": source["chunking_strategy"],
        "rerank_score": source["rerank_score"],
        "text": texts.get(source["chunk_id"]),
        "cited": source["ref"] in cited,
        "verification": verdicts.get(source["ref"], []),
    } for source in sources]


JUDGE_ERROR_REASON = "The citation judge call failed; this citation could not be verified."


def redact_judge_errors(verification):
    """Judge failures carry raw client error text (may name upstream routes): replace it."""
    if not verification:
        return verification
    for claim in verification["claims"]:
        for citation in claim["citations"]:
            if citation["verdict"] == "error":
                citation["reason"] = JUDGE_ERROR_REASON
    for flag in verification["flagged"]:
        if flag["problem"] == "error":
            flag["reason"] = JUDGE_ERROR_REASON
    return verification


def ask(question, retrieval_mode, correction):
    if retrieval_mode not in RETRIEVAL_MODES:
        raise errors.InvalidInput(f"Unknown retrieval mode {retrieval_mode!r}.")
    require_index()

    started = time.perf_counter()
    result = _run_pipeline(question, retrieval_mode, correction)
    redact_judge_errors(result["verification"])
    latency_ms = int((time.perf_counter() - started) * 1000)

    return {
        "question": result["question"],
        "retrieval_mode": retrieval_mode,
        "status": result["status"],
        "evidence_status": result["evidence_status"],
        "answer": result["answer"],
        "parts": result["parts"],
        "evidence": build_evidence(result),
        "citation_verification": result["verification"],
        "confidence": result["confidence"],
        "correction": result["retrieval"]["correction"],
        "grade": result["retrieval"]["grade"],
        "insufficient_evidence": result["insufficient_evidence"],
        "latency_ms": latency_ms,
    }


# ---------------------------------------------------------------- health / config / startup

def gateway_reachable(timeout=0.5):
    """TCP connect to the configured LLM endpoint: cheap, no model call."""
    url = urlparse(config.LLM_BASE_URL)
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        with socket.create_connection((url.hostname, port), timeout=timeout):
            return True
    except OSError:
        return False


def health():
    try:
        chroma, bm25 = index_counts()
        index = {"available": chroma > 0, "chroma_chunks": chroma, "bm25_chunks": bm25,
                 "in_sync": chroma == bm25}
    except Exception as exc:  # report, never fail the health endpoint
        index = {"available": False, "chroma_chunks": 0, "bm25_chunks": 0, "in_sync": False,
                 "error": getattr(exc, "message", type(exc).__name__)}
    models = {"embedding": get_embedding_model.cache_info().currsize > 0,
              "reranker": get_reranker.cache_info().currsize > 0}
    reachable = gateway_reachable()
    ok = index["available"] and index["in_sync"] and reachable
    return {"status": "ok" if ok else "degraded", "api": "ok", "index": index,
            "models_loaded": models, "llm_gateway_reachable": reachable}


def runtime_config():
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "reranker_model": config.RERANKER_MODEL,
        "llm_model_alias": config.LLM_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "dense_top_k": config.DENSE_TOP_K,
        "sparse_top_k": config.SPARSE_TOP_K,
        "fusion_top_k": config.FUSION_TOP_K,
        "reranker_top_k": config.RERANK_TOP_K,
        "final_top_k": config.FINAL_TOP_K,
        "rrf": {"k": config.RRF_K, "dense_weight": config.DENSE_WEIGHT,
                "sparse_weight": config.SPARSE_WEIGHT},
        "dedup_threshold": config.DEDUP_THRESHOLD,
        "correction_default": config.CORRECTION_ENABLED,
        "max_correction_retries": config.MAX_CORRECTION_RETRIES,
        "confidence_weights": dict(config.CONFIDENCE_WEIGHTS),
        "default_retrieval_mode": config.RETRIEVAL_MODE,
        "retrieval_modes": list(RETRIEVAL_MODES),
        "chunking_strategies": list(CHUNKING_STRATEGIES),
        "supported_file_types": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_mb": MAX_UPLOAD_MB,
    }


def env_flag(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def startup():
    """Load models once (avoids racing lazy loads under concurrent requests) and
    optionally seed the sample corpus into an empty index."""
    if env_flag("RAG_PRELOAD_MODELS", True):
        get_embedding_model()
        get_reranker()
        logger.info("embedding and reranker models loaded")
    if env_flag("RAG_SEED_ON_START", False):
        chroma, _ = index_counts()
        if chroma == 0:
            logger.info("index empty: seeding sample corpus from %s", SAMPLE_CORPUS_DIR)
            for item in seed_sample_corpus():
                logger.info("seeded %s: %d chunks", item["source_document"], item["chunks_indexed"])
