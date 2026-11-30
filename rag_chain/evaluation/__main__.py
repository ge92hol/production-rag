"""HotpotQA evaluation CLI. Run from rag_chain/:

  python -m evaluation build-benchmark              # (re)create the frozen subset
  python -m evaluation verify-benchmark             # check the frozen file is reproducible
  python -m evaluation build-index --chunking recursive
  python -m evaluation run --chunking recursive --configs A B C D
  python -m evaluation report results/x/*.jsonl --compare configs --out results/x/report
"""
import argparse
import json
import sys
from pathlib import Path

from evaluation import benchmark
from evaluation.storage import DEFAULT_INDEX_ROOT, STRATEGIES, use_eval_indexes

DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"  # git-ignored


def benchmark_info(path):
    path = Path(path)
    manifest_path = path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    sha = benchmark.sha256_file(path)
    if manifest and manifest["sha256"] != sha:
        raise ValueError(f"{path} does not match the sha256 in {manifest_path}")
    return {"benchmark_id": path.stem, "path": str(path), "sha256": sha,
            "source": manifest.get("source"), "seed": manifest.get("selection", {}).get("seed")}


def cmd_build_benchmark(args):
    if Path(args.output).exists() and not args.overwrite:
        sys.exit(f"{args.output} exists (frozen); pass --overwrite to regenerate it.")
    path, manifest = benchmark.build_benchmark(args.output, args.size, args.seed)
    print(f"Wrote {path} ({len(manifest['case_ids'])} cases, sha256 {manifest['sha256']})")


def cmd_verify_benchmark(args):
    import pandas as pd
    manifest = json.loads(Path(args.benchmark).with_suffix(".manifest.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(benchmark.download_raw())
    cases = [benchmark.row_to_case(row) for _, row in df.iterrows()]
    selected, _ = benchmark.select_cases(cases, manifest["selection"]["size"], manifest["selection"]["seed"])
    frozen = benchmark.load_benchmark(args.benchmark)
    checks = {
        "file sha256 matches manifest": benchmark.sha256_file(args.benchmark) == manifest["sha256"],
        "re-selection reproduces case IDs (same order)": [c["case_id"] for c in selected] == manifest["case_ids"],
        "frozen file case IDs match manifest": [c["case_id"] for c in frozen] == manifest["case_ids"],
        "frozen records equal regenerated records": frozen == selected,
    }
    for name, ok in checks.items():
        print(f"{'OK  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(checks.values()) else 1)


def cmd_build_index(args):
    paths = use_eval_indexes(args.chunking, args.index_root)
    from evaluation.indexing import build_index
    cases = benchmark.load_benchmark(args.benchmark, args.limit)
    manifest = build_index(cases, args.chunking, paths, benchmark_info(args.benchmark))
    print(json.dumps({k: manifest[k] for k in (
        "chunking_strategy", "collection", "corpus_documents", "indexed_documents", "indexed_chunks",
        "chunks_per_document", "chunk_chars", "gold_titles_missing_from_index", "build_seconds")}, indent=2))
    print(f"gold facts not inside any single chunk: {len(manifest['gold_facts_not_in_any_single_chunk'])}")
    print(f"Index: {paths['dir']}")


def cmd_run(args):
    paths = use_eval_indexes(args.chunking, args.index_root)
    from evaluation.indexing import load_index_manifest
    from evaluation.run import make_config, preset_config, run_experiment
    if args.retrieval:
        reranker = args.reranker if args.reranker is not None else args.retrieval == "hybrid"
        configs = [make_config(args.retrieval, reranker, args.correction, args.chunking, args.name)]
    else:
        configs = [preset_config(key, args.chunking) for key in args.configs]
    cases = benchmark.load_benchmark(args.benchmark, args.limit)
    written = run_experiment(cases, configs, args.chunking, paths, load_index_manifest(paths),
                             benchmark_info(args.benchmark), args.output_dir, args.resume, args.overwrite)
    print("Results:", *written, sep="\n  ")


def cmd_report(args):
    from evaluation.report import build_report
    out, problems = build_report(args.results, args.compare, args.out, args.allow_mismatch)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"Wrote {out}/report.md, summary.csv, summary.json")


def main():
    parser = argparse.ArgumentParser(prog="python -m evaluation", description="HotpotQA RAG evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-benchmark", help="Download pinned HotpotQA and freeze the subset")
    p.add_argument("--output", default=benchmark.DEFAULT_BENCHMARK)
    p.add_argument("--size", type=int, default=benchmark.DEFAULT_SIZE)
    p.add_argument("--seed", type=int, default=benchmark.DEFAULT_SEED)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_build_benchmark)

    p = sub.add_parser("verify-benchmark", help="Re-run the selection and compare with the frozen file")
    p.add_argument("--benchmark", default=benchmark.DEFAULT_BENCHMARK)
    p.set_defaults(func=cmd_verify_benchmark)

    for name, func, helptext in (("build-index", cmd_build_index, "Build the isolated eval index"),
                                 ("run", cmd_run, "Run benchmark cases through the pipeline")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--chunking", choices=STRATEGIES, required=True)
        p.add_argument("--benchmark", default=benchmark.DEFAULT_BENCHMARK)
        p.add_argument("--limit", type=int, help="Use only the first N frozen cases (smoke tests)")
        p.add_argument("--index-root", default=DEFAULT_INDEX_ROOT)
        p.set_defaults(func=func)
        if name == "run":
            p.add_argument("--configs", nargs="+", choices=sorted(("A", "B", "C", "D")), default=["C"],
                           help="A vector-only, B hybrid, C hybrid+reranker, D C+correction")
            p.add_argument("--retrieval", choices=("dense", "hybrid"),
                           help="Custom config instead of --configs")
            p.add_argument("--reranker", action=argparse.BooleanOptionalAction,
                           help="Default: on for hybrid, off for dense")
            p.add_argument("--correction", action=argparse.BooleanOptionalAction, default=False)
            p.add_argument("--name", help="Name for a custom config")
            p.add_argument("--output-dir", default=DEFAULT_RESULTS / "default")
            group = p.add_mutually_exclusive_group()
            group.add_argument("--resume", action="store_true", help="Skip cases already stored without error")
            group.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("report", help="Summaries and comparison tables from result JSONL files")
    p.add_argument("results", nargs="+")
    p.add_argument("--compare", choices=("configs", "chunking"))
    p.add_argument("--out", required=True)
    p.add_argument("--allow-mismatch", action="store_true")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
