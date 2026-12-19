from functools import lru_cache

from config.settings import Settings, settings
from llm.factory import get_llm_client
from llm.base import BaseLLMClient
from cache.memory import MemoryCache
from services.summarizer import SummarizationService


@lru_cache()
def get_settings() -> Settings:
    """Get application settings (cached singleton)."""
    return settings


@lru_cache()
def get_llm_client_instance() -> BaseLLMClient:
    """Get LLM client instance (cached singleton)."""
    return get_llm_client()


@lru_cache()
def get_cache() -> MemoryCache:
    """Get cache instance (cached singleton)."""
    current_settings = get_settings()
    return MemoryCache(
        maxsize=current_settings.cache_max_size,
        ttl_seconds=current_settings.cache_ttl_seconds
    )


@lru_cache()
def get_summarization_service() -> SummarizationService:
    """Get summarization service instance (cached singleton)."""
    llm_client = get_llm_client_instance()
    cache = get_cache()
    return SummarizationService(llm_client, cache)