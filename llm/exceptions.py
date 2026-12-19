class LLMBaseError(Exception):
    """Базовое исключение для ошибок LLM."""
    pass

class LLMTimeoutError(LLMBaseError):
    """Превышено время ожидания ответа от модели."""
    pass

class LLMUnavailableError(LLMBaseError):
    """Модель недоступна (сетевая ошибка, лимиты, неверный ключ)."""
    pass
