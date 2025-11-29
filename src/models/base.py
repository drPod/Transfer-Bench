"""Base interface for all LLM providers."""

from abc import ABC, abstractmethod
import time
from datetime import datetime

from ..schemas import ModelResponse


class BaseLLM(ABC):
    """Base interface for all LLM providers."""
    
    def __init__(self, model_name: str, api_key: str):
        self.model_name = model_name
        self.api_key = api_key
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response from prompt."""
        pass
    
    def generate_with_metadata(
        self,
        prompt: str,
        prompt_id: str,
        language: str,
        **kwargs
    ) -> ModelResponse:
        """Generate response with full metadata tracking."""
        start_time = time.time()
        
        response_text = self.generate(prompt, **kwargs)
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Get token counts if available
        input_tokens, output_tokens = self._get_token_counts(prompt, response_text)
        total_tokens = input_tokens + output_tokens
        
        return ModelResponse(
            prompt_id=prompt_id,
            prompt_text=prompt,
            model_name=self.model_name,
            language=language,
            response_text=response_text,
            tokens_used=total_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            timestamp=datetime.now()
        )
    
    def _get_token_counts(self, prompt: str, response: str) -> tuple[int, int]:
        """
        Get input and output token counts.
        
        Returns:
            (input_tokens, output_tokens)
        """
        # Default: rough estimation
        input_tokens = int(len(prompt.split()) * 1.3)
        output_tokens = int(len(response.split()) * 1.3)
        return input_tokens, output_tokens
    
    def _estimate_tokens(self, prompt: str, response: str) -> int:
        """Rough token estimation (override for accurate counting)."""
        input_tokens, output_tokens = self._get_token_counts(prompt, response)
        return input_tokens + output_tokens

