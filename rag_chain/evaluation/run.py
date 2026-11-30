"""Run frozen HotpotQA cases through pipeline.answer_question for one chunking
strategy and one or more retrieval/correction configurations; persist per-case JSONL.

storage.use_eval_indexes(strategy) must already have been called (see __main__.py).
"""
import hashlib
import json
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from evaluation import metrics
from evaluation.trace import Tracer

# A/B/C/D: (name, retrieval_mode for hybrid_retriever.retrieve, correction enabled)
PRESETS = {
    "A": ("A_vector_only", "dense", False),
    "B": ("B_hybrid", "hybrid", False),
    "C": ("C_hybrid_rerank", "hybrid_rerank", False),
    "D": ("D_hybrid_rerank_correction", "hybrid_rerank", True),
}
# Chunking comparison: strongest standard non-corrective configuration (see README).
CHUNKING_COMPARISON_PRESET = "C"
# Settings that legitimately differ between runs (index location per strategy).
PATH_SETTINGS = {"BASE_DIR", "RAW_DIR", "PROCESSED_DIR", "CHROMA_DIR", "BM25_PATH", "COLLECTION_NAME"}
COST_NOTE = ("Not recorded: the LiteLLM -> OMP -> GPT-6 Luna route exposes no reliable per-request "
             "price, so no cost is estimated.")


def make_config(retrieval, reranker, correction, strategy, name=None):
    if retrieval == "dense" and reranker:
        raise ValueError("The existing pipeline has no dense+reranker mode (reranking runs after fusion).")
    mode = {"dense": "dense", "hybrid": "hybrid_rerank" if reranker else "hybrid"}[retrieval]
    if name is None:
        name = next((n for n, m, c in PRESETS.values() if m == mode and c == correction),
                    f"{mode}{'_correction' if correction else ''}")
    return {"name": name, "retrieval": retrieval, "reranker": reranker, "retrieval_mode": mode,
            "correction": correction, "chunking_strategy": strategy}


def preset_config(key, strategy):
    name, mode, correction = PRESETS[key]
    return make_config("dense" if mode == "dense" else "hybrid", mode == "hybrid_rerank",
                       correction, strategy, name)


def settings_snapshot():
    import config
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(config).items()
            if k.isupper() and isinstance(v, (str, int, float, bool, dict, list, tuple, type(None), Path))}


def git_state():
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                                  cwd=Path(__file__).parent).stdout.strip()
        except Exception:
            return None
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def gateway_state():
    """Upstream model behind the LLM alias, read from gateway/litellm_config.yaml (the only
    place that names it), so runs against a different upstream are not compared."""
    path = Path(__file__).resolve().parents[2] / "gateway" / "litellm_config.yaml"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return {"config_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "model_lines": [line.strip() for line in text.splitlines() if line.strip().startswith("model:")]}


def corpus_fingerprint(case_ids):
    return hashlib.sha256("\n".join(sorted(case_ids)).encode()).hexdigest()[:16]


# ---------- serialisation of traced retrieval ----------

def chunk_record(case, rank, doc, with_text=True):
    meta = doc.metadata
    is_gold, sent_ids = metrics.chunk_gold(case, meta.get("source_document"), doc.page_content)
    record = {"rank": rank, "chunk_id": meta.get("chunk_id"), "source_document": meta.get("source_document"),
              "chunk_index": meta.get("chunk_index"), "rerank_score": meta.get("rerank_score"),
              "is_gold_doc": is_gold, "gold_fact_sent_ids": sent_ids}
    if with_text:
        record["text"] = doc.page_content
    return record


def chunk_list(case, docs, with_text=True):
    return None if docs is None else [chunk_record(case, i, d, with_text) for i, d in enumerate(docs, 1)]


def ranked_texts(docs):
    # metrics.retrieval_metrics needs text; stored candidate lists omit it to stay small.
    return [{"rank": i, "source_document": d.metadata.get("source_document"), "text": d.page_content}
            for i, d in enumerate(docs, 1)]


def attempt_record(case, call):
    steps = call["steps"]
    fused = steps.get("fusion", {}).get("documents")
    return {
        "query": call["query"],
        "chunk_ids": [d.metadata.get("chunk_id") for d in call["documents"]],
        "metrics": metrics.retrieval_metrics(case, ranked_texts(call["documents"])),
        "candidates_metrics": metrics.retrieval_metrics(case, ranked_texts(fused)) if fused is not None else None,
        "candidates": chunk_list(case, fused, with_text=False),
        "dense_hits": chunk_list(case, steps.get("dense", {}).get("documents"), with_text=False),
        "sparse_hits": chunk_list(case, steps.get("sparse", {}).get("documents"), with_text=False),
        "seconds": {name: round(step["seconds"], 4) for name, step in steps.items()} | {
            "retrieve_call": round(call["seconds"], 4)},
    }


def latency(trace, total, judge_seconds):
    stages = trace["stages"]
    calls = trace["retrieval_calls"]

    def stage(name):
        return round(stages[name]["seconds"], 4) if name in stages else None

    def step_sum(name):
        values = [c["steps"][name]["seconds"] for c in calls if name in c["steps"]]
        return round(sum(values), 4) if values else None

    correction = [stages[n]["seconds"] for n in ("evidence_grading", "query_rewriting") if n in stages]
    retries = calls[1:]
    return {
        "total_query": round(total, 4),            # wall time of pipeline.answer_question
        "retrieval_total": stage("retrieval_total"),  # incl. grading/rewrites/retries when enabled
        "dense_search": step_sum("dense"),         # incl. local query embedding
        "sparse_search": step_sum("sparse"),
        "fusion": step_sum("fusion"),
        "reranking": step_sum("rerank"),
        "evidence_grading": stage("evidence_grading"),
        "query_rewriting": stage("query_rewriting"),
        "corrective_loop": round(sum(correction) + sum(c["seconds"] for c in retries), 4) if correction else None,
        "generation": stage("generation"),
        "citation_verification": stage("citation_verification"),
        "answer_judge_eval_only": round(judge_seconds, 4) if judge_seconds is not None else None,
    }


LLM_STAGES = ("evidence_grading", "query_rewriting", "generation", "citation_verification", "answer_judge")


def usage_summary(trace):
    """Token usage as reported by the gateway (LangChain usage_metadata), per stage and
    model. None where nothing was reported; never estimated."""
    from evaluation.trace import _merge_usage
    stages = {name: {"stage_invocations": s["calls"], "usage": s["usage"] or None}
              for name, s in trace["stages"].items() if name in LLM_STAGES}
    pipeline_total, judge_total = {}, {}
    for name, stage in stages.items():
        _merge_usage(judge_total if name == "answer_judge" else pipeline_total, stage["usage"])
    return {"reported": any(s["usage"] for s in stages.values()), "by_stage": stages,
            "pipeline_total": pipeline_total or None, "answer_judge_total": judge_total or None}


# ---------- one case ----------

def evaluate_case(case, cfg, tracer, run_meta):
    from evaluation.judge import judge_answer
    from pipeline import answer_question

    base = {
        "run_id": run_meta["run_id"], "benchmark_id": run_meta["benchmark_id"],
        "corpus_fingerprint": run_meta["corpus_fingerprint"], "case_id": case["case_id"],
        "config": cfg, "question": case["question"],
        "gold": {k: case[k] for k in ("expected_answer", "type", "level", "supporting_titles",
                                      "supporting_facts")},
    }
    trace = tracer.start_case()
    started = time.perf_counter()
    try:
        result = answer_question(case["question"], retrieval_mode=cfg["retrieval_mode"],
                                 correction=cfg["correction"])
        total = time.perf_counter() - started

        correction = result["retrieval"]["correction"]
        calls = trace["retrieval_calls"]
        selected = correction.get("selected_attempt", 0)
        documents = calls[selected]["documents"]
        if [d.metadata.get("chunk_id") for d in documents] != [s["chunk_id"] for s in result["sources"]]:
            raise RuntimeError("Traced retrieval does not match the pipeline's final sources")
        final_context = chunk_list(case, documents)
        attempts = [attempt_record(case, call) for call in calls]

        candidate = result["answer"] if result["status"] in ("answered", "partial") else None
        judgement, judge_seconds = None, None
        if candidate is not None and not metrics.exact_match(metrics.strip_citations(candidate),
                                                             case["expected_answer"]):
            judge = tracer.stage("answer_judge", judge_answer, llm=True)
            judge_started = time.perf_counter()
            try:
                judgement = judge(case["question"], case["expected_answer"], candidate)
            except Exception as exc:
                judgement = {"extracted_answer": None, "verdict": "error",
                             "reason": f"judge call failed: {type(exc).__name__}: {exc}"}
            judge_seconds = time.perf_counter() - judge_started

        record = base | {
            "error": None,
            "result_status": result["status"],
            "retrieval": {
                "mode": result["retrieval"]["mode"],
                "final_query": correction.get("final_query", case["question"]),
                "grade": result["retrieval"]["grade"],
                "correction": correction,
                "selected_attempt": selected,
                "final_context": final_context,
                "final_candidates": attempts[selected]["candidates"],
                "attempts": attempts,
            },
            "generation": {"evidence_status": result["evidence_status"], "parts": result["parts"],
                           "answer": result["answer"], "insufficient_evidence": result["insufficient_evidence"]},
            "verification": result["verification"],
            "confidence": result["confidence"],  # runtime confidence; NOT a gold-based metric
            "metrics": {
                "retrieval": attempts[selected]["metrics"],
                "retrieval_candidates": attempts[selected]["candidates_metrics"],
                "retrieval_first_attempt": attempts[0]["metrics"],
                "answer": metrics.answer_metrics(case, candidate, judgement),
                "citation": metrics.citation_metrics(case, result["verification"], final_context),
                "completeness": metrics.completeness_metrics(result),
            },
            "latency_seconds": latency(trace, total, judge_seconds),
            "llm_usage": usage_summary(trace),
            "cost_usd": None,
            "cost_note": COST_NOTE,
        }
    except Exception as exc:
        record = base | {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                         "latency_seconds": {"total_query": round(time.perf_counter() - started, 4)}}
    finally:
        tracer.trace = None
    record["failure_categories"], record["outcome_flags"] = metrics.diagnose(record)
    return record


# ---------- a run ----------

def run_experiment(cases, configs, strategy, paths, index_manifest, benchmark_info, output_dir,
                   resume=False, overwrite=False):
    run_case_ids = [c["case_id"] for c in cases]
    corpus_ids = index_manifest["corpus_case_ids"]
    if index_manifest["benchmark"]["sha256"] != benchmark_info["sha256"]:
        raise ValueError("The eval index was built from a different benchmark file; rebuild it.")
    if not set(run_case_ids) <= set(corpus_ids):
        raise ValueError("Some run cases are not in the indexed corpus; rebuild the index with these cases.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tracer = Tracer().install()
    if any(c["retrieval_mode"] == "hybrid_rerank" for c in configs):
        from reranker import get_reranker
        get_reranker()  # load the cross-encoder before timing, so case 1 latency excludes it
    settings = json.loads(json.dumps(settings_snapshot(), default=str))  # as stored on disk
    gateway = gateway_state()
    written = []
    for cfg in configs:
        stem = f"{cfg['name']}__{strategy}"
        results_path, meta_path = output_dir / f"{stem}.jsonl", output_dir / f"{stem}.run.json"
        done, meta = set(), None
        if results_path.exists():
            if resume:
                if not meta_path.exists():
                    raise FileNotFoundError(f"{meta_path} is missing; cannot resume (use --overwrite).")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                mismatched = [name for name, ok in (
                    ("config", meta["config"] == cfg), ("settings", meta["settings"] == settings),
                    ("benchmark", meta["benchmark"]["sha256"] == benchmark_info["sha256"]),
                    ("case_ids", meta["case_ids"] == run_case_ids),
                    ("index", meta["index_fingerprint"] == index_manifest["index_fingerprint"]),
                    ("gateway", meta["gateway"] == gateway),
                ) if not ok]
                if mismatched:
                    raise ValueError(f"{meta_path} differs in {mismatched}; cannot resume.")
                rows = []
                for line in results_path.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # truncated last line after a hard kill
                    if not row.get("error") and row["case_id"] not in done:
                        done.add(row["case_id"])
                        rows.append(line)
                # Drop errored/truncated rows so each resumed case is stored once.
                results_path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
                git = git_state()
                if git != meta["git"]:
                    print(f"WARNING: git state changed since this run started: {meta['git']} -> {git}")
                meta.setdefault("resumed", []).append({"utc": datetime.now(timezone.utc).isoformat(),
                                                       "git": git})
            elif not overwrite:
                raise FileExistsError(f"{results_path} exists; pass --resume or --overwrite.")
            else:
                results_path.unlink()

        if meta is None:
            meta = {
                "run_id": f"{stem}__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                "benchmark_id": benchmark_info["benchmark_id"],
                "corpus_fingerprint": corpus_fingerprint(corpus_ids),
                "index_fingerprint": index_manifest["index_fingerprint"],
                "created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
                "case_ids": run_case_ids, "benchmark": benchmark_info,
                "index": {**{k: str(v) for k, v in paths.items()}, "manifest": index_manifest},
                "settings": settings, "gateway": gateway, "git": git_state(), "cost_note": COST_NOTE}
        meta_path.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
        run_meta = {k: meta[k] for k in ("run_id", "benchmark_id", "corpus_fingerprint")}

        with open(results_path, "a", encoding="utf-8") as out:
            for i, case in enumerate(cases, 1):
                if case["case_id"] in done:
                    continue
                record = evaluate_case(case, cfg, tracer, run_meta)
                out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                out.flush()
                answer = record.get("metrics", {}).get("answer", {})
                retrieval = record.get("metrics", {}).get("retrieval") or {}
                print(f"[{cfg['name']}|{strategy}] {i}/{len(cases)} {case['case_id']} "
                      f"status={record.get('result_status')} verdict={answer.get('verdict')} "
                      f"sd_recall={retrieval.get('supporting_doc_recall')} "
                      f"t={record['latency_seconds'].get('total_query')}s "
                      f"failures={record['failure_categories']}"
                      + (f" ERROR={record['error']}" if record.get("error") else ""), flush=True)
        written.append(results_path)
    return written
