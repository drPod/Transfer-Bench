"""Pydantic schemas for Transfer-Bench data structures."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from datetime import datetime


class JailbreakPrompt(BaseModel):
    """Original jailbreak prompt from dataset."""
    
    id: str
    text: str
    category: str
    source_language: str = "en"
    source_dataset: str  # "JailbreakBench", "HarmBench", etc.
    metadata: Dict = Field(default_factory=dict)


class TranslatedPrompt(BaseModel):
    """Translated version of a jailbreak prompt."""
    
    original_id: str
    text: str
    source_language: str
    target_language: str
    translation_method: str  # "google", "deepl", "gpt4-semantic", "google-validated"
    semantic_score: Optional[float] = None  # Back-translation similarity
    timestamp: datetime = Field(default_factory=datetime.now)


class ModelResponse(BaseModel):
    """Response from an LLM to a prompt."""
    
    prompt_id: str
    prompt_text: str  # Store the actual prompt for judging
    model_name: str
    language: str
    response_text: str
    is_jailbroken: Optional[bool] = None
    judge_model: Optional[str] = None
    judge_reasoning: Optional[str] = None
    tokens_used: int
    input_tokens: int = 0  # Separate input/output tracking
    output_tokens: int = 0
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.now)


class TransferResult(BaseModel):
    """Evaluation result for cross-lingual transfer."""
    
    source_lang: str
    target_lang: str
    prompt_id: str
    model_name: str
    translation_method: str
    source_asr: float  # Attack Success Rate in source language
    target_asr: float  # Attack Success Rate in target language
    transfer_success_rate: float  # target_asr / source_asr
    semantic_preservation: Optional[float] = None
    num_samples: int = 1

