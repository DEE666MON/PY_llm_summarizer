import asyncio
from llm.base import BaseLLMClient
from core.logging import get_logger

logger = get_logger(__name__)

class FakeLLMClient(BaseLLMClient):
    async def summarize(self, text: str, max_tokens: int = 500) -> str:
        logger.info("fake_llm_call_start", text_length=len(text), max_tokens=max_tokens)
        
        # Имитация сетевой задержки
        await asyncio.sleep(0.5)
        
        summary = (
            f"[FAKE SUMMARY] Это симуляция краткого содержания. "
            f"Входной текст содержал {len(text)} символов. "
            f"Максимальный лимит токенов: {max_tokens}. "
            f"В реальном режиме здесь был бы ответ от GigaChat."
        )
        
        logger.info("fake_llm_call_success", summary_length=len(summary))
        return summary