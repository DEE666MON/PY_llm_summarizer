from pydantic import BaseModel, Field


class SummarizeRequest(BaseModel):
    """Request schema for text summarization."""
    text: str = Field(
        ...,
        min_length=10,
        max_length=10000,
        description="Text to summarize (10-10000 characters)"
    )
    max_tokens: int = Field(
        default=500,
        ge=50,
        le=2000,
        description="Maximum tokens in response (50-2000)"
    )


class SummarizeResponse(BaseModel):
    """Response schema for summarization result."""
    summary: str = Field(..., description="Summarized text")
    used_fallback: bool = Field(..., description="Whether fallback response was used")
    cached: bool = Field(..., description="Whether result was retrieved from cache")


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error message")
    details: dict | None = Field(default=None, description="Additional error details")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service health status")


class MetricsResponse(BaseModel):
    """Basic metrics response."""
    cache_size: int = Field(..., description="Current cache size")
    cache_max_size: int = Field(..., description="Maximum cache capacity")