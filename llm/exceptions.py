"""Реэкспорт LLM-исключений из единой иерархии core.exceptions.

Этот модуль сохранён для обратной совместимости импортов внутри llm/.
"""
from core.exceptions import (
    LLMBaseError,
    LLMTimeoutError,
    LLMUnavailableError,
)

__all__ = ["LLMBaseError", "LLMTimeoutError", "LLMUnavailableError"]
