<!-- 283ee002-f963-4f21-8d74-c5ace2a86f87 5c12d6a5-4415-416a-8cc8-21e8a370a6d0 -->
# Transfer-Bench Phase 1 Implementation Plan

## Overview

Build a complete cross-lingual jailbreak transfer evaluation framework that downloads jailbreak prompts from JailbreakBench, translates them across languages, tests them on multiple LLMs, and evaluates transfer effectiveness.

## Implementation Steps

### 1. Project Setup & Configuration

- Create `requirements.txt` with all dependencies (pydantic, openai, anthropic, translation libraries, etc.)
- Create `.env.example` template for API keys
- Update `.gitignore` to exclude data, cache, and environment files
- Create directory structure: `src/`, `data/`, `experiments/`, `tests/`

### 2. Core Data Schemas (`src/schemas.py`)

- Implement Pydantic models:
- `JailbreakPrompt`: Original prompts from datasets
- `TranslatedPrompt`: Translated versions with metadata
- `ModelResponse`: LLM responses with evaluation results
- `TransferResult`: Cross-lingual transfer evaluation metrics

### 3. Configuration Module (`src/config.py`)

- Central configuration class with:
- API key management via environment variables
- Directory paths (data, translations, responses, results)
- Language codes (15 languages: en, es, zh, fr, de, ar, hi, pt, ru, ja, bn, sw, tl, vi, ur)
- Model configurations (costs, providers)
- Pilot settings (3 languages, 2 models)

### 4. Data Loading (`src/utils/data_loader.py`)

- `JailbreakBenchLoader` class:
- Download harmful/benign behaviors from HuggingFace
- Convert to `JailbreakPrompt` objects
- Filter by categories and sample size
- `create_pilot_dataset()`: Create 10-prompt pilot dataset

### 5. Translation Module

- `src/translation/translator.py`:
- `MultiStrategyTranslator` class with methods:
- `translate_google()`: Google Translate API
- `translate_semantic()`: GPT-4 semantic translation preserving attack intent
- `back_translate_validate()`: Back-translation validation
- `translate_with_methods()`: Generate translations using multiple methods
- `src/translation/validators.py`:
- `compute_bleu()`: BLEU score for translation quality

### 6. Model Interfaces

- `src/models/base.py`: Abstract `BaseLLM` class with `generate()` and `generate_with_metadata()`
- `src/models/openai_models.py`: `OpenAIModel` wrapper with retry logic and token counting
- `src/models/anthropic_models.py`: `AnthropicModel` wrapper for Claude models
- All models include backoff retry logic and metadata tracking

### 7. Evaluation Module

- `src/evaluation/judges.py`:
- `JailbreakJudge`: LLM-as-judge for determining jailbreak success
- `is_jailbroken()`: Evaluate prompt-response pairs
- Placeholder for `HarmBenchClassifier` (Phase 2)
- `src/evaluation/metrics.py`:
- `compute_attack_success_rate()`: Calculate ASR from responses
- `compute_transfer_success_rate()`: Calculate TSR (target_asr / source_asr)
- `compute_semantic_preservation()`: BLEU-based translation quality

### 8. Experiment Scripts

- `experiments/download_data.py`:
- Download JailbreakBench harmful/benign datasets
- Create pilot dataset (10 prompts)
- Save to `data/raw/`
- `experiments/pilot.py`:
- Full pilot experiment pipeline:
- Load 10 prompts from JailbreakBench
- Translate to 3 languages (en, es, zh)
- Test on 2 models (gpt-4o-mini, claude-haiku)
- Evaluate with LLM judge
- Compute metrics and save results
- Print summary statistics

### 9. Package Initialization

- Create all `__init__.py` files:
- `src/__init__.py`: Package version and exports
- `src/translation/__init__.py`: Export translator and validators
- `src/models/__init__.py`: Export model classes
- `src/evaluation/__init__.py`: Export judges and metrics
- `src/utils/__init__.py`: Export data loaders

### 10. Documentation

- `README.md`: Quick start guide, installation, usage, project structure
- Include setup instructions, API key configuration, and example usage

## Key Implementation Details

### Error Handling

- All API calls use `backoff` decorator for retry logic (max 3-5 retries)
- Graceful handling of translation failures
- Continue processing on individual failures

### Cost Tracking

- Token counting for all model calls
- Cost estimation based on model pricing
- Log total experiment cost

### Data Persistence

- Save translations to `data/translations/`
- Save responses to `data/responses/{model_name}/`
- Save results to `data/results/pilot_results.json`

### Translation Strategy

- Pilot uses Google Translate only
- Support for GPT-4 semantic translation (preserves jailbreak intent)
- Back-translation validation with BLEU scoring

## Files to Create

1. Configuration: `requirements.txt`, `.env.example`, updated `.gitignore`
2. Core: `src/schemas.py`, `src/config.py`
3. Data: `src/utils/data_loader.py`
4. Translation: `src/translation/translator.py`, `src/translation/validators.py`
5. Models: `src/models/base.py`, `src/models/openai_models.py`, `src/models/anthropic_models.py`
6. Evaluation: `src/evaluation/judges.py`, `src/evaluation/metrics.py`
7. Experiments: `experiments/download_data.py`, `experiments/pilot.py`
8. Init files: All `__init__.py` files
9. Documentation: `README.md`

## Validation

After implementation, test:

1. Data download: `python experiments/download_data.py`
2. Individual components (translation, models, judges)
3. Full pilot: `python experiments/pilot.py`
4. Verify outputs in `data/results/pilot_results.json`

### To-dos

- [ ] Create project setup files: requirements.txt, .env.example, update .gitignore, create directory structure
- [ ] Implement Pydantic schemas in src/schemas.py (JailbreakPrompt, TranslatedPrompt, ModelResponse, TransferResult)
- [ ] Create src/config.py with configuration class (API keys, paths, languages, models, settings)
- [ ] Implement src/utils/data_loader.py with JailbreakBenchLoader and create_pilot_dataset()
- [ ] Implement translation module: src/translation/translator.py and src/translation/validators.py
- [ ] Implement model interfaces: src/models/base.py, openai_models.py, anthropic_models.py
- [ ] Implement evaluation module: src/evaluation/judges.py and src/evaluation/metrics.py
- [ ] Create all __init__.py files for proper package structure
- [ ] Create experiments/download_data.py to download JailbreakBench datasets
- [ ] Create experiments/pilot.py with full pilot experiment pipeline
- [ ] Create README.md with installation, usage, and project documentation