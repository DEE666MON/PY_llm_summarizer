"""
Ручной smoke-тест для проверки работы LLM-клиента.
Не запускается через pytest. Используется для локальной отладки.

Запуск: python test_llm.py
"""
import asyncio

from core.logging import setup_logging
from llm.factory import get_llm_client


async def main() -> None:
    setup_logging()
    client = get_llm_client()

    test_text = (
        "Python — это высокоуровневый язык программирования общего назначения "
        "с динамической строгой типизацией и автоматическим управлением памятью, "
        "ориентированный на повышение производительности разработчика."
    )

    print("🚀 Запрос к LLM...")
    result = await client.summarize(test_text, max_tokens=100)
    print(f"✅ Результат:\n{result}")


if __name__ == "__main__":
    asyncio.run(main())
