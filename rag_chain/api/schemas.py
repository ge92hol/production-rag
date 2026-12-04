"""Pydantic request/response models: the public API contract (no LangChain objects)."""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from config import CORRECTION_ENABLED, RETRIEVAL_MODE

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]
ChunkingStrategy = Literal["fixed", "recursive", "semantic"]
MAX_QUESTION_CHARS = 2000


# ---------- /v1/ask ----------

class AskRequest(BaseModel):
    question: str = Field(description="The question to answer from the indexed documents.",
                          examples=["How do I request access to the staging environment?"])
    retrieval_mode: RetrievalMode = Field(
        default=RETRIEVAL_MODE,
        description="dense = vector only; hybrid = dense + BM25 fused with weighted RRF; "
                    "hybrid_rerank = hybrid + cross-encoder reranker.")
    correction: bool = Field(default=CORRECTION_ENABLED,
                             description="Corrective retrieval: grade evidence, rewrite and retry once if weak.")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        if len(value) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
        return value


class ClaimVerification(BaseModel):
    statement: str
    verdict: str = Field(description="supported | partially_supported | not_supported | error")
    reason: str


class EvidenceChunk(BaseModel):
    rank: int = Field(description="Position in the final retrieved list (1 = most relevant).")
    ref: int = Field(description="Context-block number used by inline citations [n].")
    chunk_id: Optional[str]
    source_document: Optional[str]
    section_heading: Optional[str]
    page_number: Optional[int]
    chunk_index: Optional[int]
    chunking_strategy: Optional[str]
    rerank_score: Optional[float] = Field(description="Cross-encoder logit (hybrid_rerank mode only).")
    text: Optional[str]
    cited: bool = Field(description="Whether the answer cites this chunk.")
    verification: list[ClaimVerification] = Field(
        description="Judge verdicts for each claim that cites this chunk.")


class Claim(BaseModel):
    statement: str
    citations: list[int]


class AnswerPart(BaseModel):
    question_part: str
    status: str
    claims: list[Claim]
    missing: str


class CitationCheck(BaseModel):
    ref: int
    chunk_id: Optional[str]
    source_document: Optional[str]
    verdict: str
    reason: str


class VerifiedClaim(BaseModel):
    part_index: int
    statement: str
    status: str = Field(description="supported | partially_supported | not_supported | uncited | unverified")
    citations: list[CitationCheck]
    invalid_refs: list[int]


class FlaggedCitation(BaseModel):
    statement: str
    ref: Optional[int]
    problem: str
    reason: str


class VerificationSummary(BaseModel):
    total_claims: int
    supported: int
    partially_supported: int
    not_supported: int
    uncited: int
    unverified: int
    total_citations: int
    supported_citations: int
    flagged_citations: int


class CitationVerification(BaseModel):
    claims: list[VerifiedClaim]
    flagged: list[FlaggedCitation]
    summary: VerificationSummary


class ConfidenceComponents(BaseModel):
    retrieval: Optional[float] = Field(description="sigmoid(cross-encoder score) of the top chunk; "
                                                   "null without the reranker.")
    citation_support: Optional[float]
    completeness: Optional[float]


class Confidence(BaseModel):
    composite: Optional[float]
    components: ConfidenceComponents
    weights: dict[str, float]


class EvidenceGrade(BaseModel):
    verdict: str
    reason: str
    missing_information: str
    relevant_blocks: list[int]


class CorrectionAttempt(BaseModel):
    query: str
    rewrite_rationale: Optional[str]
    grade: EvidenceGrade
    chunk_ids: list[Optional[str]]


class Correction(BaseModel):
    enabled: bool
    triggered: bool
    trigger_reason: Optional[str] = None
    original_query: str
    rewritten_query: Optional[str] = None
    final_query: Optional[str] = None
    retry_count: int
    max_retries: Optional[int] = None
    selected_attempt: Optional[int] = None
    attempts: list[CorrectionAttempt] = []


class DocumentToCheck(BaseModel):
    ref: int
    source_document: Optional[str]
    section_heading: Optional[str]
    page_number: Optional[int]
    chunk_id: Optional[str]


class InsufficientEvidence(BaseModel):
    decided_by: str = Field(description="retrieval | grader | generator")
    reason: str
    evidence_found: Optional[str]
    not_established: list[str]
    documents_to_check: list[DocumentToCheck]


class AskResponse(BaseModel):
    question: str
    retrieval_mode: RetrievalMode
    status: Literal["answered", "partial", "insufficient_evidence"]
    evidence_status: Optional[Literal["sufficient", "partial", "insufficient"]]
    answer: str = Field(description="Answer text with inline [n] citations (n = evidence ref).")
    parts: list[AnswerPart]
    evidence: list[EvidenceChunk]
    citation_verification: Optional[CitationVerification]
    confidence: Confidence
    correction: Correction
    grade: Optional[EvidenceGrade] = Field(description="Evidence grade of the selected retrieval attempt "
                                                       "(only when correction is enabled).")
    insufficient_evidence: Optional[InsufficientEvidence]
    latency_ms: int


# ---------- ingestion / documents / chunks ----------

class IngestResponse(BaseModel):
    status: Literal["indexed", "no_new_chunks"]
    source_document: str
    file_type: str
    chunking_strategy: ChunkingStrategy
    sections_loaded: int = Field(description="Normalised sections/pages produced by the loader.")
    chunks_created: int = Field(description="Chunks produced before deduplication.")
    chunks_indexed: int = Field(description="Unique chunks written to Chroma and BM25.")
    duplicates_skipped: int = Field(description="Near-duplicate chunks skipped (cosine > threshold).")


class DocumentSummary(BaseModel):
    source_document: str
    chunk_count: int
    chunking_strategies: list[str]
    pages: list[int] = Field(description="PDF pages covered (empty for non-paginated formats).")
    section_count: int
    sections: list[str] = Field(description="Distinct section headings (first 25).")


class DocumentList(BaseModel):
    total_documents: int
    total_chunks: int
    documents: list[DocumentSummary]


class ChunkDetail(BaseModel):
    chunk_id: str
    source_document: Optional[str]
    section_heading: Optional[str]
    page_number: Optional[int]
    chunk_index: Optional[int]
    chunking_strategy: Optional[str]
    character_count: Optional[int]
    text: str


# ---------- health / config ----------

class IndexHealth(BaseModel):
    available: bool
    chroma_chunks: int
    bm25_chunks: int
    in_sync: bool
    error: Optional[str] = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    api: Literal["ok"]
    index: IndexHealth
    models_loaded: dict[str, bool]
    llm_gateway_reachable: bool


class RuntimeConfig(BaseModel):
    embedding_model: str
    reranker_model: str
    llm_model_alias: str
    chunk_size: int
    chunk_overlap: int
    dense_top_k: int
    sparse_top_k: int
    fusion_top_k: int
    reranker_top_k: int
    final_top_k: int
    rrf: dict[str, float]
    dedup_threshold: float
    correction_default: bool
    max_correction_retries: int
    confidence_weights: dict[str, float]
    default_retrieval_mode: RetrievalMode
    retrieval_modes: list[RetrievalMode]
    chunking_strategies: list[ChunkingStrategy]
    supported_file_types: list[str]
    max_upload_mb: int


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Optional[list | dict] = None


class ErrorResponse(BaseModel):
    error: ErrorBody
