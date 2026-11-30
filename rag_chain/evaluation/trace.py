"""Observe the unmodified pipeline: per-stage wall time, intermediate retrieval lists
and LLM token usage, by wrapping the existing module-level functions in place.

Nothing is re-implemented: each wrapper calls the original function and records
its inputs/outputs. Wrappers are installed once per process with `Tracer.install()`.
"""
import time
from functools import wraps


def _merge_usage(total, usage):
    from langchain_core.messages.ai import add_usage
    for model, value in (usage or {}).items():
        total[model] = add_usage(total.get(model), value)
    return total


class Tracer:
    def __init__(self):
        self.trace = None
        self.installed = False

    def start_case(self):
        self.trace = {"retrieval_calls": [], "stages": {}}
        return self.trace

    def _stage(self, name, seconds, usage=None):
        stage = self.trace["stages"].setdefault(name, {"seconds": 0.0, "calls": 0, "usage": {}})
        stage["seconds"] += seconds
        stage["calls"] += 1
        if usage:
            _merge_usage(stage["usage"], usage)

    def stage(self, name, fn, llm=False):
        from langchain_core.callbacks import get_usage_metadata_callback

        @wraps(fn)
        def wrapper(*args, **kwargs):
            if self.trace is None:
                return fn(*args, **kwargs)
            started = time.perf_counter()
            if llm:
                with get_usage_metadata_callback() as callback:
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        self._stage(name, time.perf_counter() - started, dict(callback.usage_metadata))
            try:
                return fn(*args, **kwargs)
            finally:
                self._stage(name, time.perf_counter() - started)
        return wrapper

    def retrieve(self, fn):
        @wraps(fn)
        def wrapper(query, *args, **kwargs):
            if self.trace is None:
                return fn(query, *args, **kwargs)
            call = {"query": query, "seconds": None, "documents": None, "steps": {}}
            self.trace["retrieval_calls"].append(call)
            started = time.perf_counter()
            documents = fn(query, *args, **kwargs)
            call["seconds"] = time.perf_counter() - started
            call["documents"] = documents
            return documents
        return wrapper

    def step(self, name, fn):
        """Sub-step of the current retrieve() call (dense / sparse / fusion / rerank)."""
        @wraps(fn)
        def wrapper(*args, **kwargs):
            calls = self.trace["retrieval_calls"] if self.trace else None
            if not calls:
                return fn(*args, **kwargs)
            started = time.perf_counter()
            output = fn(*args, **kwargs)
            calls[-1]["steps"][name] = {"seconds": time.perf_counter() - started, "documents": output}
            return output
        return wrapper

    def install(self):
        if self.installed:
            return self
        import corrective_retrieval
        import hybrid_retriever
        import pipeline
        patches = [
            (pipeline, "retrieve", self.retrieve),
            (hybrid_retriever, "retrieve_dense", lambda f: self.step("dense", f)),
            (hybrid_retriever, "retrieve_bm25", lambda f: self.step("sparse", f)),
            (hybrid_retriever, "reciprocal_rank_fusion", lambda f: self.step("fusion", f)),
            (hybrid_retriever, "rerank", lambda f: self.step("rerank", f)),
            (pipeline, "run_retrieval", lambda f: self.stage("retrieval_total", f)),
            (corrective_retrieval, "grade_evidence", lambda f: self.stage("evidence_grading", f, llm=True)),
            (corrective_retrieval, "rewrite_query", lambda f: self.stage("query_rewriting", f, llm=True)),
            (pipeline, "generate_answer", lambda f: self.stage("generation", f, llm=True)),
            (pipeline, "verify_citations", lambda f: self.stage("citation_verification", f, llm=True)),
        ]
        for module, name, make in patches:
            setattr(module, name, make(getattr(module, name)))
        self.installed = True
        return self
