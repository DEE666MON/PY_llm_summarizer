"""
Ручной smoke-тест для проверки бизнес-логики и кеширования.
Не запускается через pytest. Используется для локальной отладки.

Запуск: python test_service.py
"""
import asyncio

from cache.memory import MemoryCache
from config.settings import settings
from core.logging import setup_logging
from llm.factory import get_llm_client
from services.summarizer import SummarizationService


async def main() -> None:
    setup_logging()

    # Инициализация компонентов
    llm_client = get_llm_client()
    cache = MemoryCache(
        maxsize=settings.cache_max_size,
        ttl_seconds=settings.cache_ttl_seconds
    )
    service = SummarizationService(llm_client, cache)

    test_text = (
        "Python — это высокоуровневый язык программирования общего назначения "
        "с динамической строгой типизацией и автоматическим управлением памятью. "
        "Он был создан Гвидо ван Россумом и впервые выпущен в 1991 году."
    )

    print("=" * 60)
    print("Тест 1: Первый запрос (ожидается cache_miss и вызов LLM)")
    print("=" * 60)
    result1 = await service.process(test_text, max_tokens=150)
    print(f"Результат: {result1['summary'][:50]}...")
    print(f"Использован fallback: {result1['used_fallback']} | Из кеша: {result1['cached']}\n")

    print("=" * 60)
    print("Тест 2: Повторный запрос (ожидается cache_hit, LLM не вызывается)")
    print("=" * 60)
    result2 = await service.process(test_text, max_tokens=150)
    print(f"Результат: {result2['summary'][:50]}...")
    print(f"Использован fallback: {result2['used_fallback']} | Из кеша: {result2['cached']}\n")

    print("=" * 60)
    print("Тест 3: Другой текст (ожидается новый cache_miss)")
    print("=" * 60)
    result3 = await service.process("JavaScript — это язык веб-разработки.", max_tokens=100)
    print(f"Результат: {result3['summary'][:50]}...")
    print(f"Использован fallback: {result3['used_fallback']} | Из кеша: {result3['cached']}\n")

    print("✅ Все ручные тесты завершены. Проверьте логи выше.")


if __name__ == "__main__":
    asyncio.run(main())
