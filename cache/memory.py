from typing import Optional
from cachetools import TTLCache
from core.logging import get_logger

logger = get_logger(__name__)


class MemoryCache:
    """In-memory TTL cache with hit/miss logging."""

    def __init__(self, maxsize: int, ttl_seconds: int):
        self._cache = TTLCache(maxsize=maxsize, ttl=ttl_seconds)
        self._ttl_seconds = ttl_seconds
        logger.info("cache_initialized", maxsize=maxsize, ttl_seconds=ttl_seconds)

    def _make_key(self, text: str, max_tokens: int) -> str:
        """Generate cache key from input parameters."""
        return f"{hash(text)}:{max_tokens}"

    def get(self, text: str, max_tokens: int) -> Optional[str]:
        """Get cached result. Returns None on cache miss."""
        key = self._make_key(text, max_tokens)
        result = self._cache.get(key)
        
        if result is not None:
            logger.info("cache_hit", key=key[:20], text_length=len(text))
        else:
            logger.info("cache_miss", key=key[:20], text_length=len(text))
        
        return result

    def set(self, text: str, max_tokens: int, value: str) -> None:
        """Store result in cache."""
        key = self._make_key(text, max_tokens)
        self._cache[key] = value
        logger.info("cache_set", key=key[:20], value_length=len(value))

    def clear(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()
        logger.info("cache_cleared")