"""Build an isolated HotpotQA index for one chunking strategy with the normal
Phase 1 indexing code (chunk_documents -> dedup -> Chroma + BM25 via main.index_documents).
Call storage.use_eval_indexes(strategy) before importing this module.
"""
import hashlib
import json
import statistics
import time

from langchain_core.documents import Document

from evaluation.benchmark import build_corpus, paragraph_text
from evaluation.metrics import fact_in_text


def corpus_documents(cases):
    paragraphs, conflicts = build_corpus(cases)
    documents = [
        Document(page_content=paragraph_text(title, sentences),
                 metadata={"source_document": title, "page_number": None,
                           "section_heading": "", "heading_stack": "[]"})
        for title, sentences in sorted(paragraphs.items())
    ]
    return documents, conflicts


def index_stats(chunks, cases):
    by_title = {}
    for chunk in chunks:
        by_title.setdefault(chunk.metadata["source_document"], []).append(chunk.page_content)
    gold_facts = [f for case in cases for f in case["supporting_facts"]]
    lengths = [len(c.page_content) for c in chunks]
    per_doc = [len(v) for v in by_title.values()]
    return {
        "indexed_chunks": len(chunks),
        "indexed_documents": len(by_title),
        "chunks_per_document": {"mean": round(statistics.mean(per_doc), 3) if per_doc else None,
                                "max": max(per_doc, default=None),
                                "documents_with_multiple_chunks": sum(n > 1 for n in per_doc)},
        "chunk_chars": {"mean": round(statistics.mean(lengths), 1) if lengths else None,
                        "median": statistics.median(lengths) if lengths else None,
                        "max": max(lengths, default=None)},
        "gold_titles_missing_from_index": sorted({f["title"] for f in gold_facts} - set(by_title)),
        # Upper bound on supporting-fact recall: a fact counts only if one chunk holds it whole.
        "gold_facts_not_in_any_single_chunk": [
            {"title": f["title"], "sent_id": f["sent_id"]} for f in gold_facts
            if not any(fact_in_text(f["text"], text) for text in by_title.get(f["title"], []))],
    }


def build_index(cases, strategy, paths, benchmark_info):
    from bm25_store import load_bm25_chunks
    from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
    from main import index_documents
    from vector_store import get_chroma_collection, get_embedding_model, reset_indexes

    documents, conflicts = corpus_documents(cases)
    started = time.perf_counter()
    reset_indexes()  # eval collection + eval BM25 file only (see storage.assert_isolated)
    embedding_model = get_embedding_model()
    index_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP, strategy, embedding_model)
    chunks = load_bm25_chunks()
    chroma_count = get_chroma_collection().count()
    if chroma_count != len(chunks):
        raise RuntimeError(f"Index out of sync: Chroma {chroma_count} vs BM25 {len(chunks)}")

    manifest = {
        "chunking_strategy": strategy,
        "collection": paths["collection"],
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": embedding_model.dimension,
        "benchmark": benchmark_info,
        "corpus_case_ids": [c["case_id"] for c in cases],
        # Changes on every rebuild (chunk ids are fresh UUIDs): runs/resumes on different builds differ.
        "index_fingerprint": hashlib.sha256("\n".join(sorted(
            c.metadata["chunk_id"] for c in chunks)).encode()).hexdigest()[:16],
        "corpus_documents": len(documents),
        "corpus_title_conflicts": conflicts,
        "build_seconds": round(time.perf_counter() - started, 2),
        **index_stats(chunks, cases),
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_index_manifest(paths):
    if not paths["manifest"].exists():
        raise FileNotFoundError(f"No eval index at {paths['dir']}; run `python -m evaluation "
                                f"build-index --chunking {paths['collection'].rsplit('_', 1)[-1]}` first")
    return json.loads(paths["manifest"].read_text(encoding="utf-8"))
