import pytest


def test_health_check(test_client):
    """Тест эндпоинта health check."""
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@pytest.mark.asyncio
async def test_summarize_success(async_client):
    """Тест успешного запроса к /summarize."""
    payload = {
        "text": "Длинный текст для суммаризации, который должен быть обработан.",
        "max_tokens": 100
    }
    response = await async_client.post("/summarize", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["summary"] == "Это тестовая суммаризация от мок-клиента."
    assert data["used_fallback"] is False
    assert data["cached"] is False


@pytest.mark.asyncio
async def test_summarize_validation_error(async_client):
    """Тест ошибки валидации (слишком короткий текст)."""
    payload = {
        "text": "Коротко",  # Меньше 10 символов
        "max_tokens": 100
    }
    response = await async_client.post("/summarize", json=payload)
    
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    # Проверяем, что ошибка связана с минимальной длиной
    assert any("min_length" in str(err) for err in data["detail"])


@pytest.mark.asyncio
async def test_summarize_fallback(async_client, mock_llm_client):
    """Тест возврата fallback при сбое LLM через API."""
    from llm.exceptions import LLMUnavailableError
    mock_llm_client.summarize.side_effect = LLMUnavailableError("Сбой API")
    
    payload = {
        "text": "Текст, который вызовет сбой LLM.",
        "max_tokens": 100
    }
    response = await async_client.post("/summarize", json=payload)
    
    # Сервис должен вернуть 200 с fallback-данными, а не 500
    assert response.status_code == 200
    data = response.json()
    assert data["used_fallback"] is True
    assert "недоступен" in data["summary"].lower()