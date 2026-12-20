from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient

from api.app import app
from api.deps import get_cache, get_settings, get_summarization_service
from cache.memory import MemoryCache
from config.settings import LLMProvider, Settings
from llm.base import BaseLLMClient
from services.summarizer import SummarizationService


@pytest.fixture
def mock_llm_client():
    """Фикстура для мока LLM-клиента."""
    client = AsyncMock(spec=BaseLLMClient)
    client.summarize.return_value = "Это тестовая суммаризация от мок-клиента."
    return client


@pytest.fixture
def test_cache():
    """Фикстура для изолированного кеша в тестах."""
    return MemoryCache(maxsize=10, ttl_seconds=60)


@pytest.fixture
def test_settings():
    """Фикстура для изолированных настроек в тестах."""
    return Settings(
        llm_provider=LLMProvider.FAKE,
        cache_max_size=10,
        cache_ttl_seconds=60,
    )


@pytest.fixture
def summarization_service(mock_llm_client, test_cache):
    """Фикстура сервиса с мок-клиентом и тестовым кешем."""
    return SummarizationService(llm_client=mock_llm_client, cache=test_cache)


@pytest.fixture
def override_dependencies(mock_llm_client, test_cache, test_settings):
    """Переопределение зависимостей FastAPI для полной изоляции тестов."""
    def _override_settings():
        return test_settings

    def _override_cache():
        return test_cache

    def _override_service():
        return SummarizationService(llm_client=mock_llm_client, cache=test_cache)

    app.dependency_overrides[get_settings] = _override_settings
    app.dependency_overrides[get_cache] = _override_cache
    app.dependency_overrides[get_summarization_service] = _override_service

    yield

    app.dependency_overrides.clear()


@pytest.fixture
def test_client(override_dependencies):
    """HTTP-клиент для тестирования API."""
    return TestClient(app)


@pytest.fixture
async def async_client(override_dependencies):
    """Асинхронный HTTP-клиент для тестирования API."""
    async with AsyncClient(app=app, base_url="http://test") as client:
        yield client
