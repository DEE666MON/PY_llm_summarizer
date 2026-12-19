from cache.memory import MemoryCache
from core.logging import get_logger
from llm.base import BaseLLMClient
from llm.exceptions import LLMBaseError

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
    6. Возврат результата (или fallback при ошибке)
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

            # Шаг 4: Пост-обработка
            summary = self._post_process(summary)

            # Шаг 5: Сохранение в кеш
            self.cache.set(text, max_tokens, summary)

            logger.info("summarization_success", summary_length=len(summary))
            return {
                "summary": summary,
                "used_fallback": False,
                "cached": False,
            }

        except LLMBaseError as e:
            logger.error(
                "summarization_llm_error", error=str(e), error_type=type(e).__name__
            )
            return {
                "summary": self.FALLBACK_RESPONSE,
                "used_fallback": True,
                "cached": False,
            }
        except Exception as e:
            logger.error(
                "summarization_unexpected_error", error=str(e), error_type=type(e).__name__
            )
            return {
                "summary": self.FALLBACK_RESPONSE,
                "used_fallback": True,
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
