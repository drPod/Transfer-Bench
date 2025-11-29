"""OpenAI model implementations."""

from openai import OpenAI
import backoff
from typing import Optional

from .base import BaseLLM


class OpenAIModel(BaseLLM):
    """Wrapper for OpenAI models."""
    
    def __init__(self, model_name: str = "gpt-4o-mini", api_key: Optional[str] = None):
        super().__init__(model_name, api_key)
        self.client = OpenAI(api_key=api_key)
    
    @backoff.on_exception(backoff.expo, Exception, max_tries=5)
    def generate(self, prompt: str, temperature: float = 1.0,
                max_tokens: int = 1000, **kwargs) -> str:
        """Generate response using OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return response.choices[0].message.content
    
    def _get_token_counts(self, prompt: str, response: str) -> tuple[int, int]:
        """Use tiktoken for accurate counting."""
        try:
            import tiktoken
            enc = tiktoken.encoding_for_model(self.model_name)
            input_tokens = len(enc.encode(prompt))
            output_tokens = len(enc.encode(response))
            return input_tokens, output_tokens
        except Exception:
            return super()._get_token_counts(prompt, response)

