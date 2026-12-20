import hashlib
from typing import Optional

from cachetools import TTLCache

from core.logging import get_logger

logger = get_logger(__name__)


class MemoryCache:
    """In-memory TTL-кеш с логированием попаданий (hit) и промахов (miss)."""
    def __init__(self, maxsize: int, ttl_seconds: int):
        self._cache = TTLCache(maxsize=maxsize, ttl=ttl_seconds)
        self._ttl_seconds = ttl_seconds
        logger.info("cache_initialized", maxsize=maxsize, ttl_seconds=ttl_seconds)

    @staticmethod
    def _make_key(text: str, max_tokens: int) -> str:
        """Генерация ключа кеша через SHA-256 (защита от коллизий)."""
        raw = f"{text}:{max_tokens}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @property
    def size(self) -> int:
        """Текущее количество записей в кеше (публичное API)."""
        return len(self._cache)

    @property
    def max_size(self) -> int:
        """Максимальная вместимость кеша (публичное API)."""
        return self._cache.maxsize

    def get(self, text: str, max_tokens: int) -> Optional[str]:
        """Получение кешированного результата. Возвращает None при промахе."""
        key = self._make_key(text, max_tokens)
        result = self._cache.get(key)

        if result is not None:
            logger.info("cache_hit", key=key[:16], text_length=len(text))
        else:
            logger.info("cache_miss", key=key[:16], text_length=len(text))

        return result

    def set(self, text: str, max_tokens: int, value: str) -> None:
        """Сохранение результата в кеш."""
        key = self._make_key(text, max_tokens)
        self._cache[key] = value
        logger.info("cache_set", key=key[:16], value_length=len(value))

    def clear(self) -> None:
        """Очистка всех записей кеша."""
        self._cache.clear()
        logger.info("cache_cleared")
