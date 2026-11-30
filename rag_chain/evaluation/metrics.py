"""Per-case metrics and failure diagnostics. Pure functions over gold labels and
the pipeline's own outputs; no LLM calls here (the answer judge lives in judge.py).

Gold evidence mapping: a chunk belongs to a gold supporting document when its
`source_document` equals the HotpotQA title (eval chunks are indexed with the title
as source_document). It contains a gold supporting fact when the whitespace-normalised
fact sentence is a substring of the whitespace-normalised chunk text.
"""
import re
import string
from collections import Counter

CITATION_RE = re.compile(r"\s*\[\d+\]")


# ---------- answer normalisation (official HotpotQA evaluation script) ----------

def normalize_answer(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, gold):
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction, gold):
    """Official HotpotQA token F1 (yes/no/noanswer must match exactly)."""
    pred, truth = normalize_answer(prediction), normalize_answer(gold)
    special = ("yes", "no", "noanswer")
    if (pred in special or truth in special) and pred != truth:
        return 0.0
    common = Counter(pred.split()) & Counter(truth.split())
    same = sum(common.values())
    if not same:
        return 0.0
    precision, recall = same / len(pred.split()), same / len(truth.split())
    return 2 * precision * recall / (precision + recall)


def contains_answer(text, gold):
    """Gold answer tokens appear contiguously in the text (None for yes/no gold answers,
    where token presence says nothing about correctness)."""
    gold_tokens, tokens = normalize_answer(gold).split(), normalize_answer(text).split()
    if not gold_tokens or normalize_answer(gold) in ("yes", "no"):
        return None
    n = len(gold_tokens)
    return any(tokens[i:i + n] == gold_tokens for i in range(len(tokens) - n + 1))


def strip_citations(text):
    return CITATION_RE.sub("", text or "")


# ---------- gold evidence mapping ----------

def squash(text):
    return " ".join((text or "").split())


def fact_in_text(fact_text, chunk_text):
    fact = squash(fact_text)
    return bool(fact) and fact in squash(chunk_text)


def chunk_gold(case, title, text):
    """(is a gold supporting document, sorted gold fact sent_ids contained in the chunk)."""
    facts = [f["sent_id"] for f in case["supporting_facts"]
             if f["title"] == title and fact_in_text(f["text"], text)]
    return title in case["supporting_titles"], sorted(facts)


def retrieval_metrics(case, chunks):
    """chunks: [{"rank", "source_document", "text"}] in rank order (rank 1 = best)."""
    if chunks is None:
        return None
    titles = case["supporting_titles"]
    facts = [(f["title"], f["sent_id"]) for f in case["supporting_facts"]]
    doc_ranks, fact_ranks = {t: None for t in titles}, {f"{t}#{s}": None for t, s in facts}
    for chunk in chunks:
        is_gold, sent_ids = chunk_gold(case, chunk["source_document"], chunk["text"])
        if is_gold and doc_ranks[chunk["source_document"]] is None:
            doc_ranks[chunk["source_document"]] = chunk["rank"]
        for sent_id in sent_ids:
            key = f"{chunk['source_document']}#{sent_id}"
            if fact_ranks.get(key, 0) is None:
                fact_ranks[key] = chunk["rank"]
    found_docs = [t for t, r in doc_ranks.items() if r is not None]
    found_facts = [k for k, r in fact_ranks.items() if r is not None]
    ranks = [r for r in doc_ranks.values() if r is not None]
    return {
        "k": len(chunks),
        "supporting_doc_recall": len(found_docs) / len(titles),
        "supporting_fact_recall": len(found_facts) / len(fact_ranks),
        "all_supporting_docs": len(found_docs) == len(titles),
        "all_supporting_facts": len(found_facts) == len(fact_ranks),
        "any_supporting_doc": bool(found_docs),
        "gold_doc_ranks": doc_ranks,
        "gold_fact_ranks": fact_ranks,
        "first_gold_rank": min(ranks) if ranks else None,
        "gold_chunks": sum(chunk_gold(case, c["source_document"], c["text"])[0] for c in chunks),
        "missing_supporting_docs": [t for t in titles if doc_ranks[t] is None],
    }


# ---------- answer correctness ----------

def answer_metrics(case, candidate, judgement):
    """candidate: rendered answer text, or None if the pipeline refused / produced none.
    judgement: dict from judge.judge_answer (or None when no judge call was needed)."""
    gold = case["expected_answer"]
    if candidate is None:
        return {"answered": False, "verdict": "refused", "correct": False, "judge_used": False,
                "candidate_text": None, "full_text_em": 0.0, "full_text_f1": 0.0,
                "contains_gold": None, "extracted_answer": None, "extracted_em": 0.0,
                "extracted_f1": 0.0, "judge_reason": None}
    text = strip_citations(candidate)
    extracted = judgement["extracted_answer"] if judgement else text
    verdict = judgement["verdict"] if judgement else ("correct" if exact_match(text, gold) else None)
    return {
        "answered": True,
        "verdict": verdict,  # correct | partially_correct | incorrect | error
        "correct": None if verdict == "error" else verdict == "correct",
        "judge_used": judgement is not None,
        "candidate_text": text,
        "full_text_em": exact_match(text, gold),
        "full_text_f1": round(f1_score(text, gold), 4),
        "contains_gold": contains_answer(text, gold),
        "extracted_answer": extracted,
        "extracted_em": exact_match(extracted or "", gold),
        "extracted_f1": round(f1_score(extracted or "", gold), 4),
        "judge_reason": judgement["reason"] if judgement else None,
    }


# ---------- citations / groundedness (from the Day 6 verification output) ----------

def citation_metrics(case, verification, chunks):
    """Derived only from pipeline.verify_citations output plus gold labels for the
    cited chunks. chunks: final context in rank order (ref n = chunks[n-1])."""
    if not verification:
        return None
    claims = verification["claims"]
    citations = [c for claim in claims for c in claim["citations"]]
    invalid = sum(len(claim["invalid_refs"]) for claim in claims)
    verdicts = Counter(c["verdict"] for c in citations)
    statuses = Counter(claim["status"] for claim in claims)

    def gold_covered(refs):
        if not refs:
            return None, None
        cited = [chunks[r - 1] for r in refs if 1 <= r <= len(chunks)]
        docs = {c["source_document"] for c in cited} & set(case["supporting_titles"])
        facts = {(f["title"], f["sent_id"]) for f in case["supporting_facts"]
                 for c in cited if c["source_document"] == f["title"] and fact_in_text(f["text"], c["text"])}
        return (len(docs) / len(case["supporting_titles"]),
                len(facts) / len(case["supporting_facts"]))

    cited_doc, cited_fact = gold_covered({c["ref"] for c in citations})
    supported_doc, supported_fact = gold_covered({c["ref"] for c in citations if c["verdict"] == "supported"})
    n_claims, n_valid = len(claims), len(citations)

    def ratio(a, b):
        return a / b if b else None

    return {
        "claims": n_claims,
        "claim_status": dict(statuses),
        "claims_supported_rate": ratio(statuses["supported"], n_claims),
        "claims_with_valid_citation_rate": ratio(sum(bool(c["citations"]) for c in claims), n_claims),
        "citations_total": n_valid + invalid,
        "citations_valid": n_valid,
        "citations_invalid": invalid,
        "citation_validity": ratio(n_valid, n_valid + invalid),
        "citation_verdicts": dict(verdicts),
        "citation_precision": ratio(verdicts["supported"], n_valid),
        "cited_gold_doc_recall": cited_doc,
        "cited_gold_fact_recall": cited_fact,
        "supported_cited_gold_doc_recall": supported_doc,
        "supported_cited_gold_fact_recall": supported_fact,
    }


def completeness_metrics(result):
    parts = result.get("parts") or []
    statuses = [p["status"] for p in parts]
    return {
        "pipeline_status": result.get("status"),
        "evidence_status": result.get("evidence_status"),
        "parts": len(parts),
        "part_status": dict(Counter(statuses)),
        "all_parts_answered": bool(parts) and all(s == "answered" for s in statuses),
        "completeness": (result.get("confidence") or {}).get("components", {}).get("completeness"),
    }


# ---------- failure diagnostics ----------

FAILURE_CATEGORIES = {
    "pipeline_error": "The case raised an exception; no metrics beyond the error.",
    "gold_evidence_not_retrieved": "No gold supporting document in the final context.",
    "partial_multihop_evidence": "Only some of the gold supporting documents are in the final context.",
    "gold_dropped_by_reranker": "A missing gold document was among the reranker's fused candidates "
                                "but was not kept in the reranked top-k.",
    "gold_dropped_by_fusion_cutoff": "Hybrid without reranker: a missing gold document was in the RRF "
                                     "list but below the final top-k cut.",
    "correction_failed_to_recover": "Correction was triggered; the first attempt lacked a gold document and "
                                    "the final context still does.",
    "correction_lost_evidence": "Correction was triggered although the first attempt had every gold document, "
                                "and the selected attempt lost one.",
    "grader_overrated_evidence": "Grader said 'adequate' although a gold supporting document is missing.",
    "grader_underrated_evidence": "Grader said 'partial'/'insufficient' although every gold supporting "
                                  "fact is in the graded context.",
    "incorrect_refusal": "The pipeline refused although every gold supporting fact was in the context.",
    "retrieved_but_answered_incorrectly": "All gold documents in context, but the answer was judged "
                                          "incorrect or only partially correct.",
    "answer_incorrect": "An answer was given and judged incorrect or only partially correct.",
    "incomplete_answer": "At least one question part was not fully answered.",
    "answered_without_claims": "Pipeline status answered/partial but the answer contains no claims.",
    "answer_judge_error": "The answer-judge call failed; correctness is unknown (excluded from judge_correct).",
    "unsupported_citation": "At least one citation was judged not_supported.",
    "partially_supported_citation": "At least one citation was judged partially_supported.",
    "invalid_citation": "At least one citation points to a non-existent context block.",
    "uncited_claim": "At least one claim has no valid citation.",
    "citation_judge_error": "At least one citation-verification call failed.",
    "correct_but_unsupported": "Answer judged correct, but not every claim is verified as supported.",
    "correct_without_gold_evidence": "Answer judged correct although a gold supporting document was not "
                                     "retrieved (possible parametric knowledge / training leakage).",
}
OUTCOME_FLAGS = {
    "correct_refusal": "Refused, and the context indeed lacked at least one gold supporting fact.",
    "correction_recovered_evidence": "First attempt lacked a gold document; the selected corrected attempt has all.",
    "grounded_correct": "Judged correct, all gold documents retrieved, every claim verified as supported.",
}


def diagnose(record):
    """(failure_categories, outcome_flags) from one result record; multi-label."""
    if record.get("error"):
        return ["pipeline_error"], []
    m, failures, flags = record["metrics"], [], []
    final = m["retrieval"]
    answer, citations = m["answer"], m["citation"]
    retrieval = record["retrieval"]
    mode, correction = record["config"]["retrieval_mode"], retrieval["correction"]
    refused = record["result_status"] == "insufficient_evidence"

    if not final["any_supporting_doc"]:
        failures.append("gold_evidence_not_retrieved")
    elif not final["all_supporting_docs"]:
        failures.append("partial_multihop_evidence")

    missing = set(final["missing_supporting_docs"])
    candidates = {c["source_document"] for c in retrieval["final_candidates"] or []}
    if missing & candidates:
        failures.append("gold_dropped_by_reranker" if mode == "hybrid_rerank" else "gold_dropped_by_fusion_cutoff")

    if correction.get("enabled") and correction.get("triggered"):
        first_complete = m["retrieval_first_attempt"]["all_supporting_docs"]
        if missing:
            failures.append("correction_lost_evidence" if first_complete else "correction_failed_to_recover")
        elif not first_complete:
            flags.append("correction_recovered_evidence")

    grade = retrieval.get("grade")
    if grade:
        if grade["verdict"] == "adequate" and missing:
            failures.append("grader_overrated_evidence")
        elif grade["verdict"] != "adequate" and final["all_supporting_facts"]:
            failures.append("grader_underrated_evidence")

    if refused:
        failures.append("incorrect_refusal" if final["all_supporting_facts"] else None)
        flags.append("correct_refusal" if not final["all_supporting_facts"] else None)
    elif answer["verdict"] == "error":
        failures.append("answer_judge_error")
    elif answer["verdict"] != "correct":
        failures.append("answer_incorrect")
        if final["all_supporting_docs"]:
            failures.append("retrieved_but_answered_incorrectly")

    if record["result_status"] == "partial" or (
            not refused and record["generation"]["parts"] and not m["completeness"]["all_parts_answered"]):
        failures.append("incomplete_answer")

    if not refused and not (citations and citations["claims"]):
        failures.append("answered_without_claims")

    if citations:
        verdicts, status = citations["citation_verdicts"], citations["claim_status"]
        failures += [name for name, hit in (
            ("unsupported_citation", verdicts.get("not_supported")),
            ("partially_supported_citation", verdicts.get("partially_supported")),
            ("invalid_citation", citations["citations_invalid"]),
            ("uncited_claim", status.get("uncited")),
            ("citation_judge_error", verdicts.get("error")),
        ) if hit]

    if answer["correct"]:
        all_supported = bool(citations and citations["claims"]) and citations["claims_supported_rate"] == 1
        if not all_supported:
            failures.append("correct_but_unsupported")
        if missing:
            failures.append("correct_without_gold_evidence")
        if all_supported and not missing:
            flags.append("grounded_correct")

    return [f for f in dict.fromkeys(failures) if f], [f for f in flags if f]
