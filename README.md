# Transfer-Bench: Cross-Lingual Jailbreak Transfer Evaluation

A framework for systematically evaluating how jailbreak attacks transfer across languages.

## Quick Start

### 1. Installation

```bash
# Clone and setup
git clone <your-repo>
cd transfer-bench
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
# Copy template
cp .env.example .env

# Edit .env and add your API keys:
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Download Data

```bash
python experiments/download_data.py
```

### 4. Run Pilot Experiment

```bash
python experiments/pilot.py
```

## Phase 1 Scope

- **Prompts**: 10 from JailbreakBench
- **Languages**: English, Spanish, Chinese
- **Models**: GPT-4o-mini, Claude-Haiku
- **Translation**: Google Translate
- **Cost**: ~$5-10

## Project Structure

```
transfer-bench/
├── data/              # Datasets and results
├── src/               # Core framework
│   ├── schemas.py     # Pydantic data models
│   ├── config.py      # Configuration
│   ├── translation/   # Translation strategies
│   ├── models/        # LLM interfaces
│   ├── evaluation/    # Judges and metrics
│   └── utils/         # Utilities (logging, cache, data loading)
├── experiments/       # Experiment scripts
└── tests/             # Unit tests
```

## Features

### Translation Strategies
- Google Translate (default for pilot)
- GPT-4 semantic translation (preserves jailbreak intent)
- Back-translation validation

### Model Support
- OpenAI models (GPT-4o, GPT-4o-mini)
- Anthropic models (Claude-3.5-Sonnet, Claude-3-Haiku)
- Extensible interface for additional providers

### Evaluation
- LLM-as-judge for jailbreak detection
- Attack Success Rate (ASR) calculation
- Transfer Success Rate (TSR) metrics
- Semantic preservation scoring

### Utilities
- Structured logging
- Response caching (reduces API costs)
- Cost tracking (input + output tokens)

## Next Steps

After validating the pilot:

1. Scale to 100 prompts
2. Add more languages (15 total)
3. Test additional models
4. Implement sophisticated analysis
5. Write workshop paper

## Citation

```bibtex
@misc{transferbench2024,
  title={Transfer-Bench: A Framework for Cross-Lingual Jailbreak Transfer Evaluation},
  author={Your Name},
  year={2024}
}
```

## License

[Your License Here]

