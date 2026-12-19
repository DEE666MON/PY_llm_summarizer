from config.settings import settings, LLMProvider
from llm.base import BaseLLMClient
from llm.fake_client import FakeLLMClient
from llm.gigachat_client import GigaChatClient

def get_llm_client() -> BaseLLMClient:
    """Возвращает экземпляр LLM-клиента в зависимости от конфигурации."""
    if settings.llm_provider == LLMProvider.GIGACHAT:
        if not settings.gigachat_credentials:
            raise ValueError("GigaChat credentials are required when LLM_PROVIDER=gigachat")
        return GigaChatClient()
    
    # По умолчанию или явно указан FAKE
    return FakeLLMClient()