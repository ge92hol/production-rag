"""Small live LLM smoke check; uses synthetic evidence and never touches indexes.

Run from the repository root: python rag_chain/smoke_llm.py
Requires the existing OpenAI-compatible gateway and LLM_API_KEY.
"""
from typing import Literal

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from citation_verification import verify_citations
from config import GENERATION_MODEL, GRADER_MODEL, JUDGE_MODEL, LLM_MODEL
from corrective_retrieval import EvidenceGrade, grade_evidence, rewrite_query
from generation import AnswerPart, Claim, GroundedAnswer, generate_answer, render_answer
from llm import get_chat_model, get_structured_llm


class SmokeProbe(BaseModel):
    status: Literal["ok"]


def main():
    assert LLM_MODEL == GRADER_MODEL == GENERATION_MODEL == JUDGE_MODEL
    client = get_chat_model(LLM_MODEL)
    assert isinstance(client, ChatOpenAI), "Expected the OpenAI-compatible chat client"
    assert client.model_name == LLM_MODEL
    print(f"Client: {LLM_MODEL} via {client.openai_api_base}", flush=True)

    probe = get_structured_llm(LLM_MODEL, SmokeProbe).invoke("Return status ok.")
    assert isinstance(probe, SmokeProbe) and probe.status == "ok"
    print("PASS connectivity and structured output", flush=True)

    question = "For how many days does Project Cedar retain audit logs?"
    documents = [Document(
        page_content="Project Cedar retains audit logs for 14 days.",
        metadata={"chunk_id": "smoke-cedar", "source_document": "synthetic-smoke.txt"},
    )]
    grade = grade_evidence(question, documents)
    assert grade.verdict == "adequate", grade
    assert grade.relevant_blocks == [1], grade
    print("PASS evidence grading", flush=True)

    weak_grade = EvidenceGrade(
        verdict="insufficient", reason="No audit log retention policy found.",
        missing_information="Project Cedar audit log retention period.", relevant_blocks=[],
    )
    rewrite = rewrite_query(question, [question], weak_grade)
    assert "cedar" in rewrite.query.lower() and rewrite.rationale.strip(), rewrite
    print(f"PASS query rewriting: {rewrite.query}", flush=True)

    answer = generate_answer(question, documents)
    claims = [claim for part in answer.parts for claim in part.claims]
    assert answer.evidence_status == "sufficient" and len(claims) == 1, answer
    assert claims[0].citations == [1] and "14" in claims[0].statement, answer
    rendered = render_answer(answer)
    assert "[1]" in rendered, rendered
    print(f"PASS grounded generation: {rendered}", flush=True)

    verification = verify_citations(answer, documents)
    assert verification["summary"]["supported"] == 1, verification
    assert not verification["flagged"], verification
    print("PASS citation verification (supported claim)", flush=True)

    unsupported = GroundedAnswer(
        evidence_status="sufficient", evidence_found="", parts=[AnswerPart(
            question_part=question, status="answered", missing="",
            claims=[Claim(statement="Project Cedar retains audit logs for 90 days.", citations=[1])],
        )],
    )
    rejected = verify_citations(unsupported, documents)
    assert rejected["summary"]["not_supported"] == 1, rejected
    print("PASS citation verification (contradicted claim rejected)", flush=True)
    print("PASS all live smoke checks (6 LLM calls; no retrieval or embedding calls)", flush=True)


if __name__ == "__main__":
    main()
