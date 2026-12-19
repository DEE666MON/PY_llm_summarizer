from llm.base import BaseLLMClient
from llm.exceptions import LLMBaseError
from cache.memory import MemoryCache
from core.logging import get_logger

logger = get_logger(__name__)


class SummarizationService:
    """
    Business logic orchestrator for text summarization.
    
    Pipeline:
    1. Check cache
    2. Build prompt (inside LLM client)
    3. Call LLM (with retry)
    4. Post-process response
    5. Save to cache
    6. Return result (or fallback on error)
    """

    FALLBACK_RESPONSE = (
        "Извините, сервис временно недоступен. "
        "Пожалуйста, попробуйте позже или обратитесь к администратору."
    )

    def __init__(self, llm_client: BaseLLMClient, cache: MemoryCache):
        self.llm_client = llm_client
        self.cache = cache

    async def process(self, text: str, max_tokens: int = 500) -> dict:
        """
        Process summarization request.
        
        :param text: Input text to summarize
        :param max_tokens: Max tokens in response
        :return: Dict with keys: summary, used_fallback, cached
        """
        logger.info("summarization_start", text_length=len(text), max_tokens=max_tokens)

        # Step 1: Check cache
        cached_result = self.cache.get(text, max_tokens)
        if cached_result is not None:
            logger.info("summarization_cache_hit")
            return {
                "summary": cached_result,
                "used_fallback": False,
                "cached": True,
            }

        # Step 2-3: Call LLM
        try:
            summary = await self.llm_client.summarize(text, max_tokens)
            
            # Step 4: Post-process
            summary = self._post_process(summary)
            
            # Step 5: Save to cache
            self.cache.set(text, max_tokens, summary)
            
            logger.info("summarization_success", summary_length=len(summary))
            return {
                "summary": summary,
                "used_fallback": False,
                "cached": False,
            }
            
        except LLMBaseError as e:
            logger.error("summarization_llm_error", error=str(e), error_type=type(e).__name__)
            return {
                "summary": self.FALLBACK_RESPONSE,
                "used_fallback": True,
                "cached": False,
            }
        except Exception as e:
            logger.error("summarization_unexpected_error", error=str(e), error_type=type(e).__name__)
            return {
                "summary": self.FALLBACK_RESPONSE,
                "used_fallback": True,
                "cached": False,
            }

    def _post_process(self, text: str) -> str:
        """Clean and validate LLM response."""
        if not text:
            return self.FALLBACK_RESPONSE
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Remove excessive newlines (more than 2 consecutive)
        while "\n\n\n" in text:
            text = text.replace("\n\n\n", "\n\n")
        
        # Ensure non-empty result
        if not text:
            return self.FALLBACK_RESPONSE
        
        return text