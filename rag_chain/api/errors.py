"""Service-level errors. Each maps to one HTTP status and a stable error code; the
message is safe to show to API clients (never a stack trace)."""


class ServiceError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message, details=None):
        super().__init__(message)
        self.message = message
        self.details = details


class InvalidInput(ServiceError):
    status_code = 422
    code = "invalid_input"


class UnsupportedFileType(ServiceError):
    status_code = 415
    code = "unsupported_file_type"


class PayloadTooLarge(ServiceError):
    status_code = 413
    code = "payload_too_large"


class NotFound(ServiceError):
    status_code = 404
    code = "not_found"


class IndexNotReady(ServiceError):
    status_code = 409
    code = "index_not_ready"


class IngestionFailed(ServiceError):
    status_code = 422
    code = "ingestion_failed"


class IndexWriteError(ServiceError):
    status_code = 500
    code = "index_error"


class LLMUnavailable(ServiceError):
    status_code = 503
    code = "llm_unavailable"


class LLMError(ServiceError):
    status_code = 502
    code = "llm_error"


class PipelineError(ServiceError):
    status_code = 500
    code = "pipeline_error"
