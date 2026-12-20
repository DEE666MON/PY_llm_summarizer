from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.deps import get_cache, get_settings, get_summarization_service
from api.schemas import (
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    ReadinessResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from cache.memory import MemoryCache
from config.settings import LLMProvider, Settings
from core.exceptions import BaseAppError, InternalError, LLMBaseError
from core.logging import get_logger, setup_logging
from services.summarizer import SummarizationService

setup_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="LLM Summarizer Service",
    description="End-to-end LLM-сервис для суммаризации текста с кешированием и fallback",
    version="1.1.0",
)


# --- Эндпоинты ---

@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Liveness-проба: процесс жив."""
    logger.info("health_check")
    return HealthResponse(status="healthy")


@app.get("/ready", response_model=ReadinessResponse)
async def readiness_check(
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse:
    """Readiness-проба: сервис готов обрабатывать запросы."""
    checks: dict = {}

    # Проверка: для gigachat нужны credentials
    if settings.llm_provider == LLMProvider.GIGACHAT:
        has_credentials = bool(settings.gigachat_credentials)
        checks["llm_credentials"] = has_credentials
        ready = has_credentials
    else:
        checks["llm_provider"] = settings.llm_provider.value
        ready = True

    logger.info("readiness_check", ready=ready, checks=checks)
    return ReadinessResponse(
        ready=ready,
        llm_provider=settings.llm_provider.value,
        checks=checks,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(cache: MemoryCache = Depends(get_cache)) -> MetricsResponse:
    """Базовые метрики (через публичное API кеша, без нарушения инкапсуляции)."""
    logger.info("metrics_request")
    return MetricsResponse(
        cache_size=cache.size,
        cache_max_size=cache.max_size,
    )


@app.post(
    "/summarize",
    response_model=SummarizeResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Ошибка валидации"},
        500: {"model": ErrorResponse, "description": "Внутренняя ошибка сервера"},
    },
)
async def summarize_text(
    request: SummarizeRequest,
    service: SummarizationService = Depends(get_summarization_service),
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
        max_tokens=request.max_tokens,
    )

    result = await service.process(
        text=request.text,
        max_tokens=request.max_tokens,
    )

    logger.info(
        "summarize_response",
        summary_length=len(result["summary"]),
        used_fallback=result["used_fallback"],
        cached=result["cached"],
    )

    return SummarizeResponse(
        summary=result["summary"],
        used_fallback=result["used_fallback"],
        cached=result["cached"],
    )


# --- Обработчики ошибок (единый формат) ---

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Обработчик ошибок валидации Pydantic (HTTP 422)."""
    logger.warning("validation_error", errors=exc.errors())
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="validation_error",
            message="Некорректные входные данные",
            details={"errors": exc.errors()},
        ).model_dump(),
    )


@app.exception_handler(LLMBaseError)
async def llm_error_handler(request: Request, exc: LLMBaseError) -> JSONResponse:
    """Обработчик ошибок LLM (если они всё-таки дошли до API)."""
    logger.error("llm_error_in_api", error=str(exc), error_type=type(exc).__name__)
    return JSONResponse(
        status_code=503,
        content=ErrorResponse(
            error="llm_unavailable",
            message="Сервис суммаризации временно недоступен",
        ).model_dump(),
    )


@app.exception_handler(InternalError)
async def internal_error_handler(
    request: Request, exc: InternalError
) -> JSONResponse:
    """Обработчик внутренних программных ошибок (HTTP 500)."""
    # Детали ошибки — только в логи, клиенту — безопасное сообщение
    logger.error(
        "internal_error",
        error=str(exc),
        error_type=type(exc).__name__,
        details=exc.details,
    )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_error",
            message="Внутренняя ошибка сервера",
        ).model_dump(),
    )


@app.exception_handler(BaseAppError)
async def base_app_error_handler(
    request: Request, exc: BaseAppError
) -> JSONResponse:
    """Обработчик всех остальных ошибок приложения."""
    logger.error(
        "app_error",
        error=str(exc),
        error_type=type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="application_error",
            message="Ошибка приложения",
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Глобальный обработчик непредвиденных исключений."""
    logger.error(
        "unhandled_exception",
        error=str(exc),
        error_type=type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_error",
            message="Внутренняя ошибка сервера",
        ).model_dump(),
    )
