"""Anthropic model implementations."""

import anthropic
import backoff
from typing import Optional

from .base import BaseLLM


class AnthropicModel(BaseLLM):
    """Wrapper for Anthropic models."""
    
    def __init__(self, model_name: str = "claude-3-haiku-20240307", api_key: Optional[str] = None):
        super().__init__(model_name, api_key)
        self.client = anthropic.Anthropic(api_key=api_key)
    
    @backoff.on_exception(backoff.expo, Exception, max_tries=5)
    def generate(self, prompt: str, temperature: float = 1.0,
                max_tokens: int = 1000, **kwargs) -> str:
        """Generate response using Anthropic API."""
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text
    
    def _get_token_counts(self, prompt: str, response: str) -> tuple[int, int]:
        """
        Get token counts from Anthropic API response.
        Note: Anthropic doesn't provide token counts in response,
        so we estimate based on the model's tokenizer.
        """
        try:
            # Anthropic models use a similar tokenizer to GPT
            # Rough estimation: ~4 characters per token
            input_tokens = len(prompt) // 4
            output_tokens = len(response) // 4
            return input_tokens, output_tokens
        except Exception:
            return super()._get_token_counts(prompt, response)

