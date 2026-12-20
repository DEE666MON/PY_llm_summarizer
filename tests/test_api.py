import pytest

from llm.exceptions import LLMUnavailableError


def test_health_check(test_client):
    """Тест эндпоинта health check."""
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_readiness_check_fake(test_client):
    """Readiness-check для fake-провайдера всегда готов."""
    response = test_client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is True
    assert data["llm_provider"] == "fake"


def test_metrics(test_client):
    """Тест эндпоинта метрик (через публичное API кеша)."""
    response = test_client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "cache_size" in data
    assert "cache_max_size" in data
    assert data["cache_max_size"] == 10  # из фикстуры test_cache


@pytest.mark.asyncio
async def test_summarize_success(async_client):
    """Тест успешного запроса к /summarize."""
    payload = {
        "text": "Длинный текст для суммаризации, который должен быть обработан.",
        "max_tokens": 100,
    }
    response = await async_client.post("/summarize", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["summary"] == "Это тестовая суммаризация от мок-клиента."
    assert data["used_fallback"] is False
    assert data["cached"] is False


@pytest.mark.asyncio
async def test_summarize_validation_error(async_client):
    """Тест ошибки валидации: единый формат ErrorResponse."""
    payload = {
        "text": "Коротко",  # Меньше 10 символов
        "max_tokens": 100,
    }
    response = await async_client.post("/summarize", json=payload)
    assert response.status_code == 422
    data = response.json()
    # Проверяем новый единый формат
    assert data["error"] == "validation_error"
    assert "message" in data
    assert "details" in data


@pytest.mark.asyncio
async def test_summarize_fallback(async_client, mock_llm_client):
    """Тест возврата fallback при сбое LLM через API."""
    mock_llm_client.summarize.side_effect = LLMUnavailableError("Сбой API")
    payload = {
        "text": "Текст, который вызовет сбой LLM.",
        "max_tokens": 100,
    }
    response = await async_client.post("/summarize", json=payload)
    # Сервис возвращает 200 с fallback-данными
    assert response.status_code == 200
    data = response.json()
    assert data["used_fallback"] is True
    assert "недоступен" in data["summary"].lower()
