"""FastAPI app. Route handlers stay thin: validate, call api.service, return a model.

Run from rag_chain/:  uvicorn api.main:app --port 8000
Handlers are sync `def`s on purpose: the pipeline is blocking, so FastAPI runs each
request in its worker thread pool.
"""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import service
from api.errors import ServiceError
from api.schemas import (AskRequest, AskResponse, ChunkDetail, ChunkingStrategy, DocumentList,
                         ErrorResponse, Health, IngestResponse, RuntimeConfig)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(_app):
    service.startup()
    yield


app = FastAPI(
    title="Prod_RAG API",
    version="1.0.0",
    description="Hybrid-search RAG: dense + BM25 retrieval, RRF fusion, cross-encoder reranking, "
                "corrective retrieval, grounded generation with citations, citation verification "
                "and confidence scoring.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
                   if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

ERRORS = {code: {"model": ErrorResponse} for code in (404, 409, 413, 415, 422, 500, 502, 503)}


# ---------------------------------------------------------------- error envelopes

def error_response(status_code, code, message, details=None):
    body = {"code": code, "message": message}
    if details is not None:
        body["details"] = details
    return JSONResponse(status_code=status_code, content={"error": body})


@app.middleware("http")
async def reject_oversized_uploads(request: Request, call_next):
    # Refuse before Starlette spools the multipart body to disk (the service re-checks the
    # real file size; this guards against huge bodies with an honest Content-Length).
    if request.url.path == "/v1/ingest":
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > (service.MAX_UPLOAD_MB + 1) * 1024 * 1024:
            return error_response(413, "payload_too_large", f"File exceeds {service.MAX_UPLOAD_MB} MB.")
    return await call_next(request)


@app.exception_handler(ServiceError)
async def service_error_handler(_request: Request, exc: ServiceError):
    return error_response(exc.status_code, exc.code, exc.message, exc.details)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    details = [{"field": "body" if err["type"] == "json_invalid"
                else ".".join(str(p) for p in err["loc"] if p != "body") or "body",
                "message": err["msg"].removeprefix("Value error, ")} for err in exc.errors()]
    return error_response(422, "validation_error", "The request is invalid.", details)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_request: Request, exc: StarletteHTTPException):
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return error_response(exc.status_code, code, str(exc.detail))


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return error_response(500, "internal_error", "Internal server error.")


# ---------------------------------------------------------------- routes

@app.get("/health", response_model=Health, tags=["system"])
def health():
    return service.health()


@app.get("/v1/config", response_model=RuntimeConfig, tags=["system"])
def get_config():
    return service.runtime_config()


@app.post("/v1/ask", response_model=AskResponse, responses=ERRORS, tags=["rag"])
def ask(request: AskRequest):
    return service.ask(request.question, request.retrieval_mode, request.correction)


@app.post("/v1/ingest", response_model=IngestResponse, responses=ERRORS, tags=["documents"])
def ingest(file: UploadFile = File(description="PDF, Markdown, TXT or HTML document."),
           chunking_strategy: ChunkingStrategy = Form("fixed")):
    return service.ingest_upload(file.filename, file.file, chunking_strategy)


@app.get("/v1/documents", response_model=DocumentList, responses=ERRORS, tags=["documents"])
def documents():
    return service.list_documents()


@app.get("/v1/chunks/{chunk_id}", response_model=ChunkDetail, responses=ERRORS, tags=["documents"])
def chunk(chunk_id: str):
    return service.get_chunk(chunk_id)
