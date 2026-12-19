import pytest
from llm.exceptions import LLMUnavailableError


@pytest.mark.asyncio
async def test_service_success(summarization_service, mock_llm_client):
    """Тест успешной суммаризации."""
    text = "Длинный текст для суммаризации, который должен быть обработан."
    
    result = await summarization_service.process(text, max_tokens=100)
    
    assert result["summary"] == "Это тестовая суммаризация от мок-клиента."
    assert result["used_fallback"] is False
    assert result["cached"] is False
    mock_llm_client.summarize.assert_called_once_with(text, 100)


@pytest.mark.asyncio
async def test_service_cache_hit(summarization_service, mock_llm_client):
    """Тест получения результата из кеша."""
    text = "Текст для проверки кеша."
    
    # Первый запрос (miss)
    await summarization_service.process(text, max_tokens=100)
    mock_llm_client.summarize.assert_called_once()
    
    # Сбрасываем счетчик вызовов
    mock_llm_client.summarize.reset_mock()
    
    # Второй запрос (hit)
    result = await summarization_service.process(text, max_tokens=100)
    
    assert result["cached"] is True
    assert result["used_fallback"] is False
    # LLM не должен быть вызван повторно
    mock_llm_client.summarize.assert_not_called()


@pytest.mark.asyncio
async def test_service_fallback_on_error(summarization_service, mock_llm_client):
    """Тест fallback-ответа при ошибке LLM."""
    text = "Текст, при обработке которого произойдет сбой."
    mock_llm_client.summarize.side_effect = LLMUnavailableError("Сетевая ошибка")
    
    result = await summarization_service.process(text, max_tokens=100)
    
    assert result["used_fallback"] is True
    assert result["cached"] is False
    assert "недоступен" in result["summary"].lower()