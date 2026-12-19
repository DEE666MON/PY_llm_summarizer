from pydantic import BaseModel, Field


class SummarizeRequest(BaseModel):
    """Схема запроса для суммаризации текста."""
    text: str = Field(
        ...,
        min_length=10,
        max_length=10000,
        description="Текст для суммаризации (10-10000 символов)"
    )
    max_tokens: int = Field(
        default=500,
        ge=50,
        le=2000,
        description="Максимальное количество токенов в ответе (50-2000)"
    )


class SummarizeResponse(BaseModel):
    """Схема ответа с результатом суммаризации."""
    summary: str = Field(..., description="Суммаризированный текст")
    used_fallback: bool = Field(..., description="Был ли использован fallback-ответ")
    cached: bool = Field(..., description="Был ли результат получен из кеша")


class ErrorResponse(BaseModel):
    """Схема ответа с ошибкой."""
    error: str = Field(..., description="Сообщение об ошибке")
    details: dict | None = Field(default=None, description="Дополнительные детали ошибки")


class HealthResponse(BaseModel):
    """Схема ответа проверки работоспособности (health check)."""
    status: str = Field(..., description="Статус работоспособности сервиса")


class MetricsResponse(BaseModel):
    """Схема ответа с базовыми метриками."""
    cache_size: int = Field(..., description="Текущий размер кеша")
    cache_max_size: int = Field(..., description="Максимальная вместимость кеша")
