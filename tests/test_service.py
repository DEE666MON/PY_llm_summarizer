import pytest

from core.exceptions import InternalError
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
    await summarization_service.process(text, max_tokens=100)
    mock_llm_client.summarize.assert_called_once()
    mock_llm_client.summarize.reset_mock()

    result = await summarization_service.process(text, max_tokens=100)
    assert result["cached"] is True
    assert result["used_fallback"] is False
    mock_llm_client.summarize.assert_not_called()


@pytest.mark.asyncio
async def test_service_fallback_on_llm_error(summarization_service, mock_llm_client):
    """Тест fallback-ответа при ошибке LLM (ожидаемая ошибка)."""
    text = "Текст, при обработке которого произойдет сбой LLM."
    mock_llm_client.summarize.side_effect = LLMUnavailableError("Сетевая ошибка")
    result = await summarization_service.process(text, max_tokens=100)
    assert result["used_fallback"] is True
    assert result["cached"] is False
    assert "недоступен" in result["summary"].lower()


@pytest.mark.asyncio
async def test_service_internal_error_on_postprocess(
    summarization_service, mock_llm_client
):
    """Внутренняя ошибка в постобработке -> InternalError, а не fallback."""
    text = "Текст для проверки внутренней ошибки."

    # Возвращаем число вместо строки, чтобы text.strip() вызвал AttributeError
    # Это симулирует баг в коде, а не ожидаемую ошибку LLM
    mock_llm_client.summarize.return_value = 123  # type: ignore[assignment]

    with pytest.raises(InternalError):
        await summarization_service.process(text, max_tokens=100)
