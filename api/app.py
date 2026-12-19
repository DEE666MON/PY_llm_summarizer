from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from api.deps import get_cache, get_summarization_service
from api.schemas import (
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from cache.memory import MemoryCache
from core.logging import get_logger, setup_logging
from services.summarizer import SummarizationService

setup_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="LLM Summarizer Service",
    description="End-to-end LLM-сервис для суммаризации текста с кешированием и fallback",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Эндпоинт проверки работоспособности (health check)."""
    logger.info("health_check")
    return HealthResponse(status="healthy")


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(cache: MemoryCache = Depends(get_cache)) -> MetricsResponse:
    """Эндпоинт базовых метрик."""
    logger.info("metrics_request")
    return MetricsResponse(
        cache_size=len(cache._cache),
        cache_max_size=cache._cache.maxsize
    )


@app.post(
    "/summarize",
    response_model=SummarizeResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Ошибка валидации"},
        500: {"model": ErrorResponse, "description": "Внутренняя ошибка сервера"},
    }
)
async def summarize_text(
    request: SummarizeRequest,
    service: SummarizationService = Depends(get_summarization_service)
) -> SummarizeResponse:
    """
    Суммаризация входного текста с использованием LLM.

    - **text**: Текст для суммаризации (10-10000 символов)
    - **max_tokens**: Макс. количество токенов в ответе (50-2000, по умолч. 500)

    Возвращает суммаризированный текст с метаданными о кеше и fallback.
    """
    logger.info(
        "summarize_request",
        text_length=len(request.text),
        max_tokens=request.max_tokens
    )

    try:
        result = await service.process(
            text=request.text,
            max_tokens=request.max_tokens
        )

        logger.info(
            "summarize_response",
            summary_length=len(result["summary"]),
            used_fallback=result["used_fallback"],
            cached=result["cached"]
        )

        return SummarizeResponse(
            summary=result["summary"],
            used_fallback=result["used_fallback"],
            cached=result["cached"]
        )

    except Exception as e:
        logger.error("summarize_endpoint_error", error=str(e), error_type=type(e).__name__)
        raise HTTPException(
            status_code=500,
            detail=f"Внутренняя ошибка сервера: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Глобальный обработчик необработанных исключений."""
    logger.error("unhandled_exception", error=str(exc), error_type=type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"error": "Внутренняя ошибка сервера", "details": str(exc)}
    )
