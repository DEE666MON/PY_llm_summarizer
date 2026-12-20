from cache.memory import MemoryCache
from core.exceptions import InternalError, LLMBaseError
from core.logging import get_logger
from llm.base import BaseLLMClient

logger = get_logger(__name__)


class SummarizationService:
    """
    Оркестратор бизнес-логики для суммаризации текста.

    Пайплайн:
    1. Проверка кеша
    2. Формирование промпта (внутри LLM-клиента)
    3. Вызов LLM (с механизмом повторных попыток)
    4. Пост-обработка ответа
    5. Сохранение в кеш
    6. Возврат результата (или fallback при ошибке LLM)
    """

    FALLBACK_RESPONSE = (
        "Извините, сервис временно недоступен. "
        "Пожалуйста, попробуйте позже или обратитесь к администратору."
    )

    def __init__(self, llm_client: BaseLLMClient, cache: MemoryCache):
        self.llm_client = llm_client
        self.cache = cache

    async def process(self, text: str, max_tokens: int = 500) -> dict:
        """
        Обработка запроса на суммаризацию.

        :param text: Входной текст для суммаризации
        :param max_tokens: Максимальное количество токенов в ответе
        :return: Словарь с ключами: summary, used_fallback, cached
        :raises InternalError: при программных ошибках внутри сервиса
        """
        logger.info("summarization_start", text_length=len(text), max_tokens=max_tokens)

        # Шаг 1: Проверка кеша
        cached_result = self.cache.get(text, max_tokens)
        if cached_result is not None:
            logger.info("summarization_cache_hit")
            return {
                "summary": cached_result,
                "used_fallback": False,
                "cached": True,
            }

        # Шаг 2-3: Вызов LLM
        try:
            summary = await self.llm_client.summarize(text, max_tokens)
        except LLMBaseError as e:
            # Ожидаемая ошибка внешнего сервиса -> fallback
            logger.error(
                "summarization_llm_error",
                error=str(e),
                error_type=type(e).__name__,
            )
            return {
                "summary": self.FALLBACK_RESPONSE,
                "used_fallback": True,
                "cached": False,
            }

        # Шаг 4-5: Пост-обработка и сохранение в кеш
        # Любая ошибка здесь — это баг в нашем коде, а не сбой LLM.
        try:
            summary = self._post_process(summary)
            self.cache.set(text, max_tokens, summary)
        except Exception as e:
            logger.error(
                "summarization_internal_error",
                error=str(e),
                error_type=type(e).__name__,
            )
            raise InternalError(
                "Внутренняя ошибка обработки ответа",
                details={"error_type": type(e).__name__},
            ) from e

        logger.info("summarization_success", summary_length=len(summary))
        return {
            "summary": summary,
            "used_fallback": False,
            "cached": False,
        }

    def _post_process(self, text: str) -> str:
        """Очистка и валидация ответа LLM."""
        if not text:
            return self.FALLBACK_RESPONSE

        # Удаление ведущих и завершающих пробелов
        text = text.strip()

        # Удаление избыточных переносов строк (более 2 подряд)
        while "\n\n\n" in text:
            text = text.replace("\n\n\n", "\n\n")

        # Гарантия непустого результата
        if not text:
            return self.FALLBACK_RESPONSE

        return text
