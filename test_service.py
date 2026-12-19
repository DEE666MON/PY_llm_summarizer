import asyncio
from llm.factory import get_llm_client
from cache.memory import MemoryCache
from services.summarizer import SummarizationService
from config.settings import settings
from core.logging import setup_logging


async def main():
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
        "с динамической строгой типизацией и автоматическим управлением памятью, "
        "ориентированный на повышение производительности разработчика и читаемости кода. "
        "Он был создан Гвидо ван Россумом и впервые выпущен в 1991 году. "
        "Python поддерживает несколько парадигм программирования, включая процедурное, "
        "объектно-ориентированное и функциональное программирование."
    )
    
    print("=" * 60)
    print("Тест 1: Первый запрос (должен быть cache miss)")
    print("=" * 60)
    result1 = await service.process(test_text, max_tokens=150)
    print(f"Результат:\n{result1['summary']}\n")
    print(f"Использован fallback: {result1['used_fallback']}")
    print(f"Взято из кеша: {result1['cached']}\n")
    
    print("=" * 60)
    print("Тест 2: Повторный запрос (должен быть cache hit)")
    print("=" * 60)
    result2 = await service.process(test_text, max_tokens=150)
    print(f"Результат:\n{result2['summary']}\n")
    print(f"Использован fallback: {result2['used_fallback']}")
    print(f"Взято из кеша: {result2['cached']}\n")
    
    print("=" * 60)
    print("Тест 3: Другой текст (должен быть cache miss)")
    print("=" * 60)
    result3 = await service.process("JavaScript — это язык веб-разработки.", max_tokens=100)
    print(f"Результат:\n{result3['summary']}\n")
    print(f"Использован fallback: {result3['used_fallback']}")
    print(f"Взято из кеша: {result3['cached']}\n")


if __name__ == "__main__":
    asyncio.run(main())