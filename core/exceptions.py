class BaseAppError(Exception):
    """Базовое исключение для ошибок приложения."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(BaseAppError):
    """Вызывается при ошибке валидации входных данных."""
    pass


class LLMError(BaseAppError):
    """Базовое исключение для ошибок, связанных с LLM."""
    pass


class LLMUnavailableError(LLMError):
    """Вызывается, когда сервис LLM недоступен."""
    pass


class LLMTimeoutError(LLMError):
    """Вызывается при превышении времени ожидания ответа от LLM."""
    pass


class CacheError(BaseAppError):
    """Вызывается при сбое операций с кешем."""
    pass
