class BaseAppError(Exception):
    """Base exception for application errors."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(BaseAppError):
    """Raised when input validation fails."""

    pass


class LLMError(BaseAppError):
    """Base exception for LLM-related errors."""

    pass


class LLMUnavailableError(LLMError):
    """Raised when LLM service is unavailable."""

    pass


class LLMTimeoutError(LLMError):
    """Raised when LLM request times out."""

    pass


class CacheError(BaseAppError):
    """Raised when cache operations fail."""

    pass