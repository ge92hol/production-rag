"""Answer-correctness LLM judge: compares the candidate answer to the supplied gold
answer only (no outside knowledge, no retrieved context). Uses the shared llm.py
client and the same JUDGE_MODEL alias as citation verification.
"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from config import JUDGE_MODEL
from llm import get_structured_llm


class AnswerJudgement(BaseModel):
    extracted_answer: str = Field(
        description="The shortest span of the candidate that answers the question, copied from the "
                    "candidate (not from the gold answer). For a yes/no question, write 'yes' or 'no' "
                    "according to what the candidate concludes, even if it never uses that word. Empty "
                    "if the candidate gives no answer.")
    verdict: Literal["correct", "partially_correct", "incorrect"] = Field(
        description="correct: the candidate's answer means the same as the gold answer (paraphrase, "
                    "aliases, extra correct detail are fine); partially_correct: it contains the gold "
                    "answer only in part, or hedges between it and another answer; incorrect: otherwise.")
    reason: str = Field(description="One sentence justifying the verdict.")


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You grade a question-answering system against a reference answer. Compare the "
     "candidate answer ONLY to the gold answer given. Do not use outside knowledge and do "
     "not judge whether either answer is true in the real world; the gold answer is "
     "correct by definition. Ignore citation markers and supporting explanation; judge "
     "the answer the candidate gives to the question. If the gold answer is 'yes' or "
     "'no', extracted_answer must be exactly 'yes' or 'no' (the candidate's conclusion)."),
    ("human", "Question:\n{question}\n\nGold answer:\n{gold}\n\nCandidate answer:\n{candidate}"),
])


def judge_answer(question, gold, candidate):
    chain = JUDGE_PROMPT | get_structured_llm(JUDGE_MODEL, AnswerJudgement)
    return chain.invoke({"question": question, "gold": gold, "candidate": candidate}).model_dump()
