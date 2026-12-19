from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import JSONResponse

from api.schemas import (
    SummarizeRequest,
    SummarizeResponse,
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
)
from api.deps import get_summarization_service, get_cache
from services.summarizer import SummarizationService
from cache.memory import MemoryCache
from core.logging import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="LLM Summarizer Service",
    description="End-to-end LLM service for text summarization with caching and fallback",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    logger.info("health_check")
    return HealthResponse(status="healthy")


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(cache: MemoryCache = Depends(get_cache)) -> MetricsResponse:
    """Basic metrics endpoint."""
    logger.info("metrics_request")
    return MetricsResponse(
        cache_size=len(cache._cache),
        cache_max_size=cache._cache.maxsize
    )


@app.post(
    "/summarize",
    response_model=SummarizeResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Validation Error"},
        500: {"model": ErrorResponse, "description": "Internal Server Error"},
    }
)
async def summarize_text(
    request: SummarizeRequest,
    service: SummarizationService = Depends(get_summarization_service)
) -> SummarizeResponse:
    """
    Summarize input text using LLM.
    
    - **text**: Text to summarize (10-10000 characters)
    - **max_tokens**: Maximum tokens in response (50-2000, default: 500)
    
    Returns summarized text with metadata about fallback usage and caching.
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
            detail=f"Internal server error: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error("unhandled_exception", error=str(exc), error_type=type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "details": str(exc)}
    )