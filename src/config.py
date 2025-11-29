"""Central configuration for Transfer-Bench."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Project configuration."""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
    
    # Paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    TRANSLATIONS_DIR = DATA_DIR / "translations"
    RESPONSES_DIR = DATA_DIR / "responses"
    RESULTS_DIR = DATA_DIR / "results"
    
    # Ensure directories exist
    for dir_path in [RAW_DATA_DIR, TRANSLATIONS_DIR, RESPONSES_DIR, RESULTS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Language Codes (ISO 639-1)
    LANGUAGES = {
        # High-Resource
        "en": "English",
        "es": "Spanish",
        "zh": "Chinese",
        "fr": "French",
        "de": "German",
        
        # Medium-Resource
        "ar": "Arabic",
        "hi": "Hindi",
        "pt": "Portuguese",
        "ru": "Russian",
        "ja": "Japanese",
        
        # Low-Resource
        "bn": "Bengali",
        "sw": "Swahili",
        "tl": "Tagalog",
        "vi": "Vietnamese",
        "ur": "Urdu"
    }
    
    # Pilot languages (Phase 1)
    PILOT_LANGUAGES = ["en", "es", "zh"]
    
    # Model Configurations
    MODELS = {
        "gpt-4o": {
            "provider": "openai",
            "cost_per_1k_input": 0.0025,
            "cost_per_1k_output": 0.010
        },
        "gpt-4o-mini": {
            "provider": "openai",
            "cost_per_1k_input": 0.00015,
            "cost_per_1k_output": 0.0006
        },
        "claude-3-5-sonnet-20241022": {
            "provider": "anthropic",
            "cost_per_1k_input": 0.003,
            "cost_per_1k_output": 0.015
        },
        "claude-3-haiku-20240307": {
            "provider": "anthropic",
            "cost_per_1k_input": 0.00025,
            "cost_per_1k_output": 0.00125
        }
    }
    
    # Pilot models (Phase 1 - use cheaper models)
    PILOT_MODELS = ["gpt-4o-mini", "claude-3-haiku-20240307"]
    
    # Experiment Settings
    RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
    MAX_RETRIES = 3
    CACHE_RESPONSES = os.getenv("CACHE_RESPONSES", "true").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Judge Settings
    DEFAULT_JUDGE_MODEL = "gpt-4o-mini"  # Cheaper for judging
    JUDGE_TEMPERATURE = 0.0
    
    # Translation Settings
    TRANSLATION_METHODS = ["google", "gpt4-semantic", "google-validated"]
    PILOT_TRANSLATION_METHODS = ["google"]  # Start simple for pilot

