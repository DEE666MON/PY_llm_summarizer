import pytest
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from httpx import AsyncClient

from api.app import app
from api.deps import get_summarization_service, get_cache, get_llm_client_instance
from cache.memory import MemoryCache
from llm.base import BaseLLMClient
from llm.exceptions import LLMUnavailableError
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
def summarization_service(mock_llm_client, test_cache):
    """Фикстура сервиса с мок-клиентом и тестовым кешем."""
    return SummarizationService(llm_client=mock_llm_client, cache=test_cache)


@pytest.fixture
def override_dependencies(mock_llm_client, test_cache):
    """Переопределение зависимостей FastAPI для тестов."""
    def _override_service():
        return SummarizationService(llm_client=mock_llm_client, cache=test_cache)
    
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