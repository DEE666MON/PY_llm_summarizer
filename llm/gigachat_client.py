import asyncio

from gigachat import GigaChat
from gigachat.exceptions import GigaChatException
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from config.settings import settings
from core.logging import get_logger
from llm.base import BaseLLMClient
from llm.exceptions import LLMTimeoutError, LLMUnavailableError

logger = get_logger(__name__)

class GigaChatClient(BaseLLMClient):
    def __init__(self):
        self.client = GigaChat(
            credentials=settings.gigachat_credentials,
            scope=settings.gigachat_scope,
            verify_ssl_certs=settings.gigachat_verify_ssl_certs,
            model=settings.gigachat_model,
            timeout=settings.gigachat_timeout,
        )

    @retry(
        stop=stop_after_attempt(settings.retry_max_attempts),
        wait=wait_fixed(settings.retry_wait_seconds),
        retry=retry_if_exception_type((LLMUnavailableError, LLMTimeoutError, GigaChatException)),
        reraise=True,
    )
    async def summarize(self, text: str, max_tokens: int = 500) -> str:
        logger.info("gigachat_call_start", text_length=len(text), max_tokens=max_tokens)

        # NOTE (ограничения SDK gigachat 0.1.16):
        # - Метод chat() принимает только строку prompt, а не список messages.
        #   Поэтому system- и user-инструкции объединяются в один промпт.
        # - Параметр max_tokens не поддерживается как аргумент API.
        #   Ограничение длины передаётся как текстовая просьба к модели.
        # При обновлении SDK до версии с поддержкой ChatCompletionRequest
        # рекомендуется перейти на раздельные сообщения и параметр max_tokens.
        prompt = (
            "[SYSTEM] Ты полезный ассистент, который делает краткие, "
            "структурированные и точные суммаризации текста.\n\n"
            f"[USER] Сделай краткую выжимку (саммари) следующего текста. "
            f"Постарайся уложиться примерно в {max_tokens} токенов.\n\n"
            f"Текст для суммаризации:\n{text}"
        )

        try:
            # Передаём только строку промпта, как того требует SDK версии 0.1.16
            response = await asyncio.to_thread(
                self.client.chat,
                prompt
            )

            # Безопасное извлечение текста из ответа
            if hasattr(response, 'choices') and response.choices:
                summary = response.choices[0].message.content
            elif hasattr(response, 'text'):
                summary = response.text
            else:
                summary = str(response)

            logger.info("gigachat_call_success", summary_length=len(summary))
            return summary

        except TimeoutError as e:
            logger.error("gigachat_call_timeout", error=str(e))
            raise LLMTimeoutError("Превышено время ожидания ответа от LLM") from e
        except Exception as e:
            logger.error("gigachat_call_failed", error=str(e), error_type=type(e).__name__)
            raise LLMUnavailableError(f"Ошибка вызова LLM: {str(e)}") from e
