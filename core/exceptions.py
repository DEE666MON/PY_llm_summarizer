"""Единая иерархия исключений приложения."""


class BaseAppError(Exception):
    """Базовое исключение для всех ошибок приложения."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


# --- Ошибки валидации ---

class ValidationError(BaseAppError):
    """Ошибка валидации входных данных."""
    pass


# --- Ошибки LLM ---

class LLMBaseError(BaseAppError):
    """Базовое исключение для ошибок, связанных с LLM."""
    pass


class LLMUnavailableError(LLMBaseError):
    """Сервис LLM недоступен (сеть, лимиты, неверный ключ)."""
    pass


class LLMTimeoutError(LLMBaseError):
    """Превышено время ожидания ответа от LLM."""
    pass


# --- Ошибки кеша ---

class CacheError(BaseAppError):
    """Сбой операций с кешем."""
    pass


# --- Внутренние ошибки приложения ---

class InternalError(BaseAppError):
    """Внутренняя программная ошибка (баг в коде)."""
    pass
