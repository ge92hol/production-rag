"""Frozen HotpotQA benchmark: deterministic subset selection, JSONL storage, corpus.

The subset is chosen only from dataset fields (type, well-formedness) and a seed,
never from pipeline behaviour. The frozen JSONL is the source of truth for every
experiment; the raw parquet is needed only to (re)generate it.
"""
import hashlib
import json
import random
import urllib.request
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = EVAL_DIR / "benchmarks"
DEFAULT_BENCHMARK = BENCHMARK_DIR / "hotpotqa_dev_distractor_50.jsonl"
RAW_DIR = EVAL_DIR.parent / "data" / "hotpotqa"  # git-ignored download cache

HF_REPO = "hotpotqa/hotpot_qa"
HF_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"  # pinned dataset commit
HF_FILE = "distractor/validation-00000-of-00001.parquet"
HF_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
DEFAULT_SEED = 20261129
DEFAULT_SIZE = 50


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_raw(raw_dir=RAW_DIR):
    path = Path(raw_dir) / "validation.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{HF_FILE}"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    actual = sha256_file(path)
    if actual != HF_SHA256:
        raise ValueError(f"{path} sha256 {actual} != pinned {HF_SHA256}")
    return path


def row_to_case(row):
    context = [{"title": str(title), "sentences": [str(s) for s in sentences]}
               for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])]
    by_title = {c["title"]: c["sentences"] for c in context}
    facts = []
    for title, sent_id in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]):
        title, sent_id = str(title), int(sent_id)
        sentences = by_title.get(title, [])
        facts.append({"title": title, "sent_id": sent_id,
                      "text": sentences[sent_id] if 0 <= sent_id < len(sentences) else None})
    return {
        "case_id": str(row["id"]),
        "question": str(row["question"]),
        "expected_answer": str(row["answer"]),
        "type": str(row["type"]),
        "level": str(row["level"]),
        "supporting_titles": list(dict.fromkeys(f["title"] for f in facts)),
        "supporting_facts": facts,
        "context": context,
    }


def is_well_formed(case):
    """Selection filter: data integrity only (no difficulty or performance criteria)."""
    titles = [c["title"] for c in case["context"]]
    return (bool(case["expected_answer"].strip())
            and len(titles) == len(set(titles))
            and len(case["supporting_titles"]) == 2
            and all(f["text"] and f["text"].strip() for f in case["supporting_facts"]))


def select_cases(cases, size, seed):
    """Stratified by question type in proportion to the full split (largest remainder),
    then a seeded sample within each stratum over cases sorted by id."""
    eligible = sorted((c for c in cases if is_well_formed(c)), key=lambda c: c["case_id"])
    strata = {}
    for case in eligible:
        strata.setdefault(case["type"], []).append(case)
    quotas = {t: size * len(cs) / len(eligible) for t, cs in sorted(strata.items())}
    counts = {t: int(q) for t, q in quotas.items()}
    for t in sorted(quotas, key=lambda t: (counts[t] - quotas[t], t))[:size - sum(counts.values())]:
        counts[t] += 1
    rng = random.Random(seed)
    selected = []
    for t in sorted(strata):
        selected.extend(rng.sample(strata[t], counts[t]))
    rng.shuffle(selected)  # mix types so a --limit prefix is not single-type
    return selected, {"eligible": len(eligible), "strata": {t: len(cs) for t, cs in strata.items()},
                      "selected_per_type": counts}


def build_benchmark(output=DEFAULT_BENCHMARK, size=DEFAULT_SIZE, seed=DEFAULT_SEED, raw_dir=RAW_DIR):
    import pandas as pd
    raw_path = download_raw(raw_dir)
    df = pd.read_parquet(raw_path)
    cases = [row_to_case(row) for _, row in df.iterrows()]
    selected, stats = select_cases(cases, size, seed)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for case in selected:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    manifest = {
        "benchmark_id": output.stem,
        "file": output.name,
        "sha256": sha256_file(output),
        "source": {"dataset": "HotpotQA", "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
                   "hf_file": HF_FILE, "raw_sha256": HF_SHA256, "config": "distractor",
                   "split": "validation (official dev_distractor_v1)", "rows": len(cases),
                   "license": "CC BY-SA 4.0 (HotpotQA, Yang et al. 2018, https://hotpotqa.github.io/)"},
        "selection": {
            "seed": seed, "size": size,
            "filter": "non-empty answer; unique context titles; exactly 2 supporting titles; "
                      "every supporting fact resolves to a non-empty context sentence",
            "method": "stratified by `type` proportional to the eligible split (largest remainder); "
                      "random.Random(seed).sample per type over cases sorted by id; then shuffled "
                      "with the same RNG. No pipeline results are used.",
            **stats,
        },
        "case_ids": [c["case_id"] for c in selected],
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output, manifest


def load_benchmark(path=DEFAULT_BENCHMARK, limit=None):
    with open(path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    return cases[:limit] if limit else cases


def paragraph_text(title, sentences):
    # The title is the first line so dense/BM25 retrieval can match the entity name,
    # as in standard HotpotQA retrieval setups. Sentences keep their original spacing.
    return f"{title}\n\n{''.join(sentences).strip()}"


def build_corpus(cases):
    """Union of the cases' context paragraphs, one per Wikipedia title.

    Returns (paragraphs, conflicts): paragraphs maps title -> sentences; a conflict
    is a title whose sentences differ between cases (first occurrence is kept).
    """
    paragraphs, conflicts = {}, []
    for case in cases:
        for item in case["context"]:
            existing = paragraphs.setdefault(item["title"], item["sentences"])
            if existing != item["sentences"]:
                conflicts.append({"title": item["title"], "case_id": case["case_id"]})
    return paragraphs, conflicts
