"""Aggregate per-case JSONL results into summary JSON/CSV and Markdown comparison tables.

Means are macro-averages over cases where the metric is defined (n shown for
conditional metrics). Errored cases count toward `errors` and are excluded from
metric means. Refusals count as incorrect answers.
"""
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from evaluation.metrics import FAILURE_CATEGORIES, OUTCOME_FLAGS
from evaluation.run import PATH_SETTINGS


def get(record, *path):
    value = record
    for key in path:
        if value is None:
            return None
        value = value.get(key) if isinstance(value, dict) else None
    return value


def mean(values):
    values = [float(v) for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def quantile(values, q):
    """Nearest-rank quantile (no interpolation)."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return round(values[max(0, math.ceil(q * len(values)) - 1)], 3)


def first_gold_rr(record):
    rank = get(record, "metrics", "retrieval", "first_gold_rank")
    return 1 / rank if rank else 0.0


def total_tokens(record):
    usage = get(record, "llm_usage", "pipeline_total")
    return sum(v.get("total_tokens", 0) for v in usage.values()) if usage else None


def answered(extract):
    """Citation/groundedness means cover answered cases only (refusals are in refusal_rate)."""
    return lambda r: None if r["result_status"] == "insufficient_evidence" else extract(r)


# (column, extractor over an OK record) — order = report order.
METRICS = [
    # retrieval quality vs. HotpotQA gold (final top-k context handed to generation)
    ("sd_recall", lambda r: get(r, "metrics", "retrieval", "supporting_doc_recall")),
    ("sf_recall", lambda r: get(r, "metrics", "retrieval", "supporting_fact_recall")),
    ("all_sd_retrieved", lambda r: get(r, "metrics", "retrieval", "all_supporting_docs")),
    ("all_sf_retrieved", lambda r: get(r, "metrics", "retrieval", "all_supporting_facts")),
    ("mrr_first_gold", first_gold_rr),
    ("candidate_sd_recall", lambda r: get(r, "metrics", "retrieval_candidates", "supporting_doc_recall")),
    # answer correctness vs. gold answer
    ("judge_correct", lambda r: get(r, "metrics", "answer", "correct")),
    ("judge_partially_correct", lambda r: get(r, "metrics", "answer", "verdict") == "partially_correct"),
    ("extracted_em", lambda r: get(r, "metrics", "answer", "extracted_em")),
    ("extracted_f1", lambda r: get(r, "metrics", "answer", "extracted_f1")),
    ("contains_gold", lambda r: get(r, "metrics", "answer", "contains_gold")),
    ("refusal_rate", lambda r: r["result_status"] == "insufficient_evidence"),
    ("grounded_correct", lambda r: "grounded_correct" in r["outcome_flags"]),
    # groundedness / citations (Day 6 verification output)
    ("claims_supported", answered(lambda r: get(r, "metrics", "citation", "claims_supported_rate"))),
    ("citation_precision", answered(lambda r: get(r, "metrics", "citation", "citation_precision"))),
    ("citation_validity", answered(lambda r: get(r, "metrics", "citation", "citation_validity"))),
    ("citation_coverage", answered(lambda r: get(r, "metrics", "citation", "claims_with_valid_citation_rate"))),
    ("supported_cited_gold_sd", answered(lambda r: get(r, "metrics", "citation", "supported_cited_gold_doc_recall"))),
    # completeness (generator's part statuses)
    ("all_parts_answered", lambda r: get(r, "metrics", "completeness", "all_parts_answered")
     if r["result_status"] != "insufficient_evidence" else None),
    ("completeness", lambda r: get(r, "metrics", "completeness", "completeness")),
    # runtime confidence (NOT gold-based; for calibration analysis only)
    ("runtime_confidence", lambda r: get(r, "confidence", "composite")),
    # correction
    ("correction_triggered", lambda r: get(r, "retrieval", "correction", "triggered")
     if get(r, "config", "correction") else None),
    # latency (seconds)
    ("latency_total_mean", lambda r: get(r, "latency_seconds", "total_query")),
    ("latency_retrieval_mean", lambda r: get(r, "latency_seconds", "retrieval_total")),
    ("latency_rerank_mean", lambda r: get(r, "latency_seconds", "reranking")),
    ("latency_correction_mean", lambda r: get(r, "latency_seconds", "corrective_loop")),
    ("latency_generation_mean", lambda r: get(r, "latency_seconds", "generation")),
    ("latency_verification_mean", lambda r: get(r, "latency_seconds", "citation_verification")),
    ("pipeline_tokens_mean", total_tokens),
]
MAIN_COLUMNS = ["n", "errors", "sd_recall", "sf_recall", "all_sd_retrieved", "mrr_first_gold",
                "judge_correct", "extracted_f1", "refusal_rate", "grounded_correct", "claims_supported",
                "citation_precision", "citation_validity", "all_parts_answered",
                "latency_total_p50", "latency_total_mean", "pipeline_tokens_mean"]
CHUNK_COLUMNS = ["indexed_chunks", "mean_chunk_chars", "docs_with_multiple_chunks",
                 "facts_not_in_single_chunk"]


def load_run(path):
    path = Path(path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = json.loads(path.with_suffix(".run.json").read_text(encoding="utf-8"))
    return meta, records


def summarize(meta, records):
    ok = [r for r in records if not r.get("error")]
    index = meta["index"]["manifest"]
    row = {"config": meta["config"]["name"], "chunking": meta["config"]["chunking_strategy"],
           "retrieval_mode": meta["config"]["retrieval_mode"], "correction": meta["config"]["correction"],
           "n": len(records), "errors": len(records) - len(ok)}
    for name, extract in METRICS:
        values = [extract(r) for r in ok]
        row[name] = mean(values)
        row[f"{name}__n"] = sum(v is not None for v in values)
    totals = [get(r, "latency_seconds", "total_query") for r in ok]
    row["latency_total_p50"] = round(statistics.median(totals), 3) if totals else None
    row["latency_total_p90"] = quantile(totals, 0.9)
    row["tokens_reported_cases"] = sum(bool(get(r, "llm_usage", "reported")) for r in ok)
    row["indexed_chunks"] = index["indexed_chunks"]
    row["mean_chunk_chars"] = index["chunk_chars"]["mean"]
    row["docs_with_multiple_chunks"] = index["chunks_per_document"]["documents_with_multiple_chunks"]
    row["facts_not_in_single_chunk"] = len(index["gold_facts_not_in_any_single_chunk"])
    failures = Counter(f for r in records for f in r["failure_categories"])
    flags = Counter(f for r in records for f in r["outcome_flags"])
    return row, failures, flags


def check_comparable(runs, compare):
    """Same completed cases, corpus, benchmark, settings and upstream model; only the
    compared dimension may differ (and the index, for a chunking comparison)."""
    problems = []
    for meta, records in runs:
        ids = [r["case_id"] for r in records]
        ok = {r["case_id"] for r in records if not r.get("error")}
        if len(ids) != len(set(ids)):
            problems.append(f"{meta['run_id']}: duplicate case rows")
        if ok != set(meta["case_ids"]):
            problems.append(f"{meta['run_id']}: {len(set(meta['case_ids']) - ok)} of "
                            f"{len(meta['case_ids'])} cases missing or errored")
    first = runs[0][0]
    for meta, _ in runs[1:]:
        if meta["case_ids"] != first["case_ids"]:
            problems.append(f"{meta['run_id']}: different case IDs")
        if meta["corpus_fingerprint"] != first["corpus_fingerprint"]:
            problems.append(f"{meta['run_id']}: different indexed corpus")
        if meta["benchmark"]["sha256"] != first["benchmark"]["sha256"]:
            problems.append(f"{meta['run_id']}: different benchmark file")
        if meta.get("gateway") != first.get("gateway"):
            problems.append(f"{meta['run_id']}: different gateway upstream model config")
        settings = {k: v for k, v in meta["settings"].items() if k not in PATH_SETTINGS}
        base = {k: v for k, v in first["settings"].items() if k not in PATH_SETTINGS}
        if settings != base:
            diff = sorted(k for k in settings.keys() | base.keys() if settings.get(k) != base.get(k))
            problems.append(f"{meta['run_id']}: different settings {diff}")
        if compare == "chunking":
            same = {k: v for k, v in meta["config"].items() if k != "chunking_strategy"}
            if same != {k: v for k, v in first["config"].items() if k != "chunking_strategy"}:
                problems.append(f"{meta['run_id']}: retrieval configuration differs (only chunking may vary)")
        if compare == "configs":
            if meta["config"]["chunking_strategy"] != first["config"]["chunking_strategy"]:
                problems.append(f"{meta['run_id']}: chunking differs (only the A/B/C/D config may vary)")
            if meta.get("index_fingerprint") != first.get("index_fingerprint"):
                problems.append(f"{meta['run_id']}: different index build (rebuilt between runs)")
    return problems


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown_table(rows, columns, key):
    lines = [f"| {key} | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 1)]
    lines += [f"| {row[key]} | " + " | ".join(fmt(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def build_report(paths, compare, out_dir, allow_mismatch=False):
    runs = [load_run(p) for p in paths]
    metas = [m for m, _ in runs]
    problems = check_comparable(runs, compare)
    if problems and not allow_mismatch:
        raise ValueError("Runs are not comparable:\n  " + "\n  ".join(problems))

    summaries = [summarize(meta, records) for meta, records in runs]
    rows = [s[0] for s in summaries]
    key = "chunking" if compare == "chunking" else "config"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    categories = list(FAILURE_CATEGORIES) + list(OUTCOME_FLAGS)
    failure_rows = [{key: row[key], **{c: (failures + flags).get(c, 0) for c in categories}}
                    for row, (_, failures, flags) in zip(rows, summaries)]
    (out_dir / "summary.json").write_text(json.dumps({
        "compare": compare, "comparability_problems": problems, "runs": rows,
        "failure_counts": failure_rows, "run_files": [str(p) for p in paths],
        "failure_definitions": FAILURE_CATEGORIES, "outcome_definitions": OUTCOME_FLAGS,
    }, indent=2) + "\n", encoding="utf-8")

    used = [c for c in categories if any(r[c] for r in failure_rows)]
    title = {"chunking": "Chunking strategy comparison", "configs": "A/B/C/D configuration comparison"}
    fixed = (f"Fixed: config `{metas[0]['config']['name']}`" if compare == "chunking"
             else f"Fixed: chunking `{metas[0]['config']['chunking_strategy']}`")
    md = [f"# {title.get(compare, 'Evaluation summary')}", "",
          f"Benchmark `{metas[0]['benchmark_id']}`, {rows[0]['n']} cases, corpus `{metas[0]['corpus_fingerprint']}`. "
          + (fixed if compare else ""), ""]
    if problems:
        md += ["**Comparability problems (report generated with --allow-mismatch):**", ""]
        md += [f"- {p}" for p in problems] + [""]
    md += ["## Main metrics", "", markdown_table(rows, MAIN_COLUMNS, key), ""]
    if compare == "chunking":
        md += ["## Index statistics", "", markdown_table(rows, CHUNK_COLUMNS, key), ""]
    md += ["## Failure categories (case counts, multi-label)", "",
           markdown_table(failure_rows, used, key) if used else "_none_", "",
           "See summary.csv for every metric (with `__n` = cases where the metric is defined).", ""]
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    return out_dir, problems
