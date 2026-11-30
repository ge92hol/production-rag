# HotpotQA evaluation

A reproducible benchmark of the RAG pipeline on a frozen HotpotQA subset. It compares
retrieval/correction configurations (A/B/C/D) and chunking strategies
(fixed/recursive/semantic) under identical settings. Run everything from `rag_chain/`
with the LLM gateway running (`gateway/gateway.sh start`). Embeddings are local (`BAAI/bge-base-en-v1.5`).

## Benchmark

| | |
|---|---|
| Source | HotpotQA, HF `hotpotqa/hotpot_qa`, config `distractor`, split `validation` (official `dev_distractor_v1`, 7,405 cases, all `hard`) |
| Version | HF revision `1908d6afbbead072334abe2965f91bd2709910ab`; parquet sha256 `c20b638c…7c6` (checked on load) |
| Filter | non-empty answer; unique context titles; exactly 2 supporting titles; every supporting fact resolves to a non-empty sentence (7,404 eligible) |
| Selection | stratified by `type` in proportion to the eligible split (40 bridge / 10 comparison); `random.Random(20261129).sample` per type over cases sorted by id, then shuffled with the same RNG |
| Frozen file | `benchmarks/hotpotqa_dev_distractor_50.jsonl` plus `.manifest.json` (sha256, seed, criteria, ordered case IDs) |

The frozen file is derived from HotpotQA (Yang et al., 2018, https://hotpotqa.github.io/),
licensed CC BY-SA 4.0; it is redistributed here under the same licence.

No pipeline output is used for selection. `python -m evaluation verify-benchmark` reruns
the selection from the raw parquet and checks that it reproduces the frozen file exactly.

Each JSONL case contains `case_id`, `question`, `expected_answer`, `type`, `level`,
`supporting_titles`, `supporting_facts` (`title`, `sent_id`, sentence `text`) and the
original `context` (10 paragraphs: `title` plus `sentences`).

**Leakage.** Gold answers and labels are never passed to retrieval or generation. Only
`question` goes through `pipeline.answer_question`. Gold labels are used afterwards, by
the metrics and by the answer judge (which sees the gold answer, not the context). The
corpus contains HotpotQA's own context paragraphs, so an answer appears in the corpus
only where it appears in the original data.

## Corpus and index isolation

- **Corpus:** the union of the selected cases' context paragraphs, one document per
  Wikipedia title (500 for the full 50). Every case's distractors are in the shared pool,
  so retrieval is over all paragraphs, not just the 10 per question. Document text is
  `"<title>\n\n<paragraph>"`, and `source_document` is the title.
- **Indexing:** the normal Phase 1 path (`main.index_documents` → `chunk_documents` →
  dedup → Chroma + BM25) with the normal `CHUNK_SIZE` and `CHUNK_OVERLAP`. The raw/processed
  document store is never written.
- **Isolation:** `config.py` reads `RAG_CHROMA_DIR`, `RAG_BM25_PATH` and
  `RAG_COLLECTION_NAME` (unset = normal indexes). `storage.use_eval_indexes` sets them
  before any pipeline import, to `data/eval_indexes/<strategy>/` (git-ignored) with
  collection `hotpotqa_eval_<strategy>`. It raises if the resolved paths or collection
  equal the production ones, or if pipeline modules were already imported.
- Each index writes `index_manifest.json`: benchmark sha256, corpus case IDs, chunk
  counts, chunk-size distribution, gold titles missing from the index, and gold facts not
  contained whole in any single chunk (the upper bound on fact recall).

## Configurations

All configurations go through `pipeline.answer_question` unchanged. The runner only
chooses `retrieval_mode` and `correction`.

| Preset | Name | retrieval_mode | correction |
|---|---|---|---|
| A | `A_vector_only` | `dense` | off |
| B | `B_hybrid` | `hybrid` (dense + BM25, weighted RRF) | off |
| C | `C_hybrid_rerank` | `hybrid_rerank` (+ cross-encoder) | off |
| D | `D_hybrid_rerank_correction` | `hybrid_rerank` | on (`MAX_CORRECTION_RETRIES`) |

You can also build a custom config: `--retrieval {dense,hybrid} --[no-]reranker
--[no-]correction [--name …]`. The existing pipeline has no dense + reranker mode.

Chunking: `fixed`, `recursive` or `semantic` (`--chunking`). Each has its own index.

- **Chunking comparison:** uses preset **C**. It is the strongest standard configuration
  without correction. Correction adds LLM-driven query rewrites, which would mix
  rewrite variance into the chunking effect.
- **A/B/C/D comparison:** uses **recursive** chunking, chosen up front (structure-aware,
  no extra embedding cost) and not picked from benchmark results.
- **Fixed across all runs:** top-k (`DENSE/SPARSE_TOP_K`, `FUSION_TOP_K`, `FINAL_TOP_K`),
  weights, thresholds and models. `report --compare` refuses runs whose settings, cases
  or corpus differ, or where anything other than the compared dimension varies.

Each run stores the full `config.py` snapshot, git commit/dirty flag, benchmark
sha256 and index manifest in `<config>__<strategy>.run.json`.

**Corpus caveat.** HotpotQA paragraphs are short: about 15% of the 500 are longer
than `CHUNK_SIZE`=800. The three strategies only differ on those paragraphs, so expect
small chunking differences. Check `docs_with_multiple_chunks` in the report.

## Observation (no pipeline changes)

`trace.py` wraps the existing functions in place. It records outputs and times but does
not reimplement them. Wrapped: `pipeline.retrieve`, `run_retrieval`, `generate_answer`
and `verify_citations`; `hybrid_retriever.retrieve_dense`, `retrieve_bm25`,
`reciprocal_rank_fusion` and `rerank`; `corrective_retrieval.grade_evidence` and
`rewrite_query`. Token usage comes from LangChain `usage_metadata` (reported by LiteLLM)
for each LLM stage. The cross-encoder is loaded before timing starts.

## Metrics (per case)

**Gold mapping.** A chunk is a *gold document* chunk when its `source_document` equals
a supporting title. It *contains a gold fact* when the whitespace-normalised fact
sentence is a substring of the chunk text. A fact split across two chunks does not
count; the index manifest lists those facts.

**Retrieval** (gold-based, over the final top-k context handed to generation; separate
from the runtime `retrieval_confidence`):
- `supporting_doc_recall`: gold titles present / 2.
- `supporting_fact_recall`: gold facts contained / number of facts.
- `all_supporting_docs`, `all_supporting_facts`, `any_supporting_doc`: booleans.
- `gold_doc_ranks`, `gold_fact_ranks`, `first_gold_rank`: report column `mrr_first_gold`
  = 1/first_gold_rank, or 0 if no gold chunk.
- `retrieval_candidates`: the same metrics over the RRF list (B/C/D) before cut-off or
  reranking.
- `retrieval_first_attempt`: the same metrics over the first, uncorrected attempt (D).

**Answer correctness** (against `expected_answer`):
- `full_text_em` / `full_text_f1`: official HotpotQA normalisation and EM/F1 on the
  rendered answer with `[n]` markers stripped. EM is near zero by construction, because
  answers are long-form.
- `contains_gold`: the normalised gold tokens appear contiguously in the answer. `null`
  for yes/no gold answers.
- `verdict`: the LLM judge (`judge.py`, same Luna alias) compares the candidate to the
  gold answer only, with no context and no outside knowledge. Values: `correct`,
  `partially_correct`, `incorrect`. The judge is skipped when the full text already
  matches exactly. Refusals get `verdict=refused` and count as not correct.
- `extracted_em` / `extracted_f1`: official EM/F1 on the judge's extracted short answer.
- `grounded_correct` (outcome flag): judged correct, both gold documents retrieved, and
  every claim verified as supported. This is the leakage-resistant headline number.

**Groundedness and citations** (derived from the Day 6 `verify_citations` output, no
second judge):
- `claims_supported_rate`: claims with status `supported` / claims.
- `claims_with_valid_citation_rate`: citation coverage.
- `citation_validity`: valid refs / all refs.
- `citation_precision`: `supported` citation verdicts / valid citations.
- `citation_verdicts` and `claim_status`: counts per verdict and per status.
- `cited_gold_doc_recall` / `supported_cited_gold_doc_recall` (and the `_fact_` variants):
  gold evidence actually cited, or cited with a `supported` verdict.
- The runtime `confidence` (including `citation_support`) is stored as-is.

**Completeness:** the pipeline `status`, part statuses, `all_parts_answered`, and the
runtime `completeness` component (self-reported by the generator).

**Latency** (seconds, `time.perf_counter`): `total_query` (all of `answer_question`),
`retrieval_total` (including grading, rewrites and retries), `dense_search` (including
the local query embedding), `sparse_search`, `fusion`, `reranking`, `evidence_grading`,
`query_rewriting`, `corrective_loop` (grading + rewriting + retry retrievals),
`generation`, `citation_verification`, and `answer_judge_eval_only` (not part of the
query). `null` means the stage did not run.

**Tokens and cost:** `llm_usage.by_stage` and `pipeline_total` come from gateway-reported
`usage_metadata`, or are `null` if nothing was reported. `cost_usd` is always `null`: the
OMP route exposes no reliable price, and nothing is estimated.

## Failure diagnostics

Each case gets multi-label `failure_categories`, defined in
`metrics.FAILURE_CATEGORIES`:

- **Retrieval:** `gold_evidence_not_retrieved`, `partial_multihop_evidence`,
  `gold_dropped_by_reranker`, `gold_dropped_by_fusion_cutoff`.
- **Correction:** `correction_failed_to_recover`, `grader_overrated_evidence`,
  `grader_underrated_evidence`.
- **Answer:** `incorrect_refusal`, `retrieved_but_answered_incorrectly`,
  `answer_incorrect`, `incomplete_answer`.
- **Citations:** `unsupported_citation`, `partially_supported_citation`,
  `invalid_citation`, `uncited_claim`, `citation_judge_error`.
- **Answer (cont.):** `answered_without_claims` (status answered/partial but no claims),
  `answer_judge_error` (judge call failed; excluded from `judge_correct`).
- **Correction (cont.):** `correction_lost_evidence` (first attempt complete, selected attempt not).
- **Leakage signals:** `correct_but_unsupported`, `correct_without_gold_evidence`.
- **Errors:** `pipeline_error`.

There are also `outcome_flags` for non-failures: `correct_refusal`,
`correction_recovered_evidence`, `grounded_correct`.

## Result files

`<output-dir>/<config>__<strategy>.jsonl` has one record per case. Each record contains:

- `run_id`, `benchmark_id`, `corpus_fingerprint`, `case_id`, `config`, `question`,
  `gold`, `error`, `result_status`.
- `retrieval`:
  - `mode`, `final_query`, `grade`, `correction` (the pipeline's own record, including
    attempts and rewritten queries), `selected_attempt`.
  - `final_context`: rank, chunk_id, source, chunk_index, rerank_score, is_gold_doc,
    gold_fact_sent_ids, text.
  - `final_candidates`.
  - `attempts[]`: query, chunk_ids, metrics, candidates, dense/sparse hits, step times.
- `generation`: `evidence_status`, `parts` (structured claims), rendered `answer`,
  `insufficient_evidence`.
- `verification`, `confidence`.
- `metrics`: `retrieval`, `retrieval_candidates`, `retrieval_first_attempt`, `answer`,
  `citation`, `completeness`.
- `latency_seconds`, `llm_usage`, `cost_usd`, `failure_categories`, `outcome_flags`.

`report` writes `summary.csv` (every metric, plus `__n` = cases where it is defined),
`summary.json` (including failure counts and definitions) and `report.md`. Means are
macro-averages over the cases where a metric is defined. Errored cases are counted and
excluded from the means. Citation/groundedness means cover answered cases only.
`report` always flags runs with missing, errored or duplicate cases; `--compare` also
requires identical settings, benchmark, corpus, gateway upstream model, and (for
`configs`) the same index build (`index_fingerprint`).

## Commands

```bash
cd rag_chain
python -m evaluation verify-benchmark

# isolated indexes, full 500-paragraph corpus (local BGE embeddings; semantic also embeds sentences)
for s in fixed recursive semantic; do python -m evaluation build-index --chunking $s; done

# A/B/C/D experiment (recursive chunking)
python -m evaluation run --chunking recursive --configs A B C D --output-dir evaluation/results/abcd
python -m evaluation report evaluation/results/abcd/*__recursive.jsonl --compare configs \
    --out evaluation/results/abcd/report

# chunking comparison (preset C)
for s in fixed recursive semantic; do
  python -m evaluation run --chunking $s --configs C --output-dir evaluation/results/chunking
done
python -m evaluation report evaluation/results/chunking/C_hybrid_rerank__*.jsonl --compare chunking \
    --out evaluation/results/chunking/report
```

Add `--resume` to continue an interrupted run; cases that errored are retried. Add
`--limit N` (on both `build-index` and `run`) and `--index-root <dir>` for smoke tests.
