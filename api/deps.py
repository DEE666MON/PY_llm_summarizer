from functools import lru_cache

from cache.memory import MemoryCache
from config.settings import Settings, settings
from llm.base import BaseLLMClient
from llm.factory import get_llm_client
from services.summarizer import SummarizationService


@lru_cache()
def get_settings() -> Settings:
    """Получение настроек приложения (кэшированный синглтон)."""
    return settings


@lru_cache()
def get_llm_client_instance() -> BaseLLMClient:
    """Получение экземпляра LLM-клиента (кэшированный синглтон)."""
    return get_llm_client()


@lru_cache()
def get_cache() -> MemoryCache:
    """Получение экземпляра кеша (кэшированный синглтон)."""
    current_settings = get_settings()
    return MemoryCache(
        maxsize=current_settings.cache_max_size,
        ttl_seconds=current_settings.cache_ttl_seconds,
    )


@lru_cache()
def get_summarization_service() -> SummarizationService:
    """Получение экземпляра сервиса суммаризации (кэшированный синглтон)."""
    llm_client = get_llm_client_instance()
    cache = get_cache()
    return SummarizationService(llm_client, cache)
