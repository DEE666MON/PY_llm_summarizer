from enum import Enum
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    GIGACHAT = "gigachat"
    FAKE = "fake"


class Environment(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM
    llm_provider: LLMProvider = LLMProvider.FAKE
    gigachat_credentials: Optional[str] = None
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat"
    gigachat_verify_ssl_certs: bool = False
    gigachat_timeout: int = 60

    # Service
    service_host: str = "0.0.0.0"
    service_port: int = 8000
    service_env: Environment = Environment.DEVELOPMENT

    # Cache
    cache_ttl_seconds: int = 3600
    cache_max_size: int = 1000

    # Logging
    log_level: str = "INFO"
    log_format: str = "console"

    # Retry
    retry_max_attempts: int = 3
    retry_wait_seconds: int = 2


settings = Settings()
