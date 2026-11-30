"""Isolated evaluation indexes, one Chroma dir + BM25 file + collection per chunking strategy.

config.py reads RAG_CHROMA_DIR / RAG_BM25_PATH / RAG_COLLECTION_NAME at import time,
so `use_eval_indexes` must run before any pipeline module (config, vector_store, ...)
is imported. Everything is then reused unchanged, just pointed at the eval location.
"""
import os
import sys
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_ROOT = RAG_DIR / "data" / "eval_indexes"  # git-ignored (rag_chain/data/)
PRODUCTION_CHROMA_DIR = RAG_DIR / "chroma_db"
PRODUCTION_BM25_PATH = RAG_DIR / "bm25_index.pkl"
PRODUCTION_COLLECTION = "internal_documents"
STRATEGIES = ("fixed", "recursive", "semantic")


def index_paths(strategy, index_root=DEFAULT_INDEX_ROOT):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; expected one of {STRATEGIES}")
    root = Path(index_root).resolve() / strategy
    return {"dir": root, "chroma_dir": root / "chroma_db", "bm25_path": root / "bm25_index.pkl",
            "collection": f"hotpotqa_eval_{strategy}", "manifest": root / "index_manifest.json"}


def use_eval_indexes(strategy, index_root=DEFAULT_INDEX_ROOT):
    if "config" in sys.modules:
        raise RuntimeError("use_eval_indexes must be called before importing pipeline modules")
    paths = index_paths(strategy, index_root)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    os.environ["RAG_CHROMA_DIR"] = str(paths["chroma_dir"])
    os.environ["RAG_BM25_PATH"] = str(paths["bm25_path"])
    os.environ["RAG_COLLECTION_NAME"] = paths["collection"]
    assert_isolated(paths)
    return paths


def assert_isolated(paths):
    """Fail loudly if the pipeline would read/write the normal internal-document indexes."""
    import config
    chroma, bm25 = Path(config.CHROMA_DIR).resolve(), Path(config.BM25_PATH).resolve()
    problems = []
    if chroma != paths["chroma_dir"] or bm25 != paths["bm25_path"] \
            or config.COLLECTION_NAME != paths["collection"]:
        problems.append("config did not pick up the eval index overrides")
    if chroma == PRODUCTION_CHROMA_DIR.resolve() or bm25 == PRODUCTION_BM25_PATH.resolve():
        problems.append("eval index path equals the production index path")
    if config.COLLECTION_NAME == PRODUCTION_COLLECTION:
        problems.append("eval collection name equals the production collection")
    if problems:
        raise RuntimeError("Evaluation index isolation failed: " + "; ".join(problems))
