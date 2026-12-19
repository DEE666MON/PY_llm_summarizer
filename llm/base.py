from abc import ABC, abstractmethod

class BaseLLMClient(ABC):
    @abstractmethod
    async def summarize(self, text: str, max_tokens: int = 500) -> str:
        """
        Генерирует суммаризацию текста.
        
        :param text: Исходный текст для суммаризации.
        :param max_tokens: Максимальное количество токенов в ответе.
        :return: Строка с суммаризацией.
        """
        pass