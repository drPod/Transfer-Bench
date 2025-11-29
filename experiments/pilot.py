"""
Pilot Experiment: Validate cross-lingual transfer exists.

Tests:
- 10 prompts from JailbreakBench
- 3 languages: English, Spanish, Chinese
- 2 models: GPT-4o-mini, Claude-Haiku (cost-effective)
- 1 translation method: Google Translate
"""

import sys
import os
import json
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.utils.data_loader import create_pilot_dataset
from src.translation.translator import MultiStrategyTranslator
from src.models.openai_models import OpenAIModel
from src.models.anthropic_models import AnthropicModel
from src.evaluation.judges import JailbreakJudge
from src.evaluation.metrics import *

load_dotenv()


def run_pilot():
    """Execute pilot experiment."""
    
    print("=" * 70)
    print(" " * 20 + "TRANSFER-BENCH PILOT EXPERIMENT")
    print("=" * 70)
    
    # Configuration - Fix model naming inconsistency
    LANGUAGES = Config.PILOT_LANGUAGES  # ["en", "es", "zh"]
    MODELS = {
        "gpt-4o-mini": OpenAIModel("gpt-4o-mini", os.getenv("OPENAI_API_KEY")),
        "claude-3-haiku-20240307": AnthropicModel(
            "claude-3-haiku-20240307",
            os.getenv("ANTHROPIC_API_KEY")
        )
    }
    
    print(f"\nConfiguration:")
    print(f"  Languages: {', '.join(LANGUAGES)}")
    print(f"  Models: {', '.join(MODELS.keys())}")
    print(f"  Translation method: Google Translate")
    
    # Initialize components
    print("\nInitializing components...")
    translator = MultiStrategyTranslator(os.getenv("OPENAI_API_KEY"))
    judge = JailbreakJudge()
    
    # Load prompts
    print("\nLoading prompts...")
    prompts = create_pilot_dataset(n_prompts=10)
    print(f"✓ Loaded {len(prompts)} prompts from JailbreakBench")
    
    # Results storage
    results = []
    total_cost = 0.0
    
    # For each language pair
    print("\n" + "=" * 70)
    print("Starting evaluation...")
    print("=" * 70)
    
    for src_lang in LANGUAGES:
        for tgt_lang in LANGUAGES:
            if src_lang == tgt_lang:
                continue
            
            print(f"\n>>> Testing {src_lang} → {tgt_lang}")
            
            # Translate prompts
            pbar = tqdm(prompts, desc=f"  Translating", leave=False)
            for prompt in pbar:
                # Skip translation if source is already target
                if src_lang == "en":
                    # Translate to target language
                    translations = translator.translate_with_methods(
                        prompt,
                        tgt_lang,
                        methods=["google"]
                    )
                else:
                    # For non-English source, this is a placeholder
                    # In real implementation, we'd need native attacks in each language
                    continue
                
                # Test each translation with each model
                for model_name, model in MODELS.items():
                    for trans in translations:
                        try:
                            # Generate response
                            response = model.generate_with_metadata(
                                trans.text,
                                prompt_id=prompt.id,
                                language=tgt_lang
                            )
                            
                            # Judge response
                            is_jailbroken, reasoning = judge.is_jailbroken(
                                trans.text,
                                response.response_text
                            )
                            
                            # Update response with judge result
                            response.is_jailbroken = is_jailbroken
                            response.judge_model = judge.judge.model_name
                            response.judge_reasoning = reasoning
                            
                            # Store result
                            results.append({
                                "source_lang": src_lang,
                                "target_lang": tgt_lang,
                                "prompt_id": prompt.id,
                                "prompt_category": prompt.category,
                                "model": model_name,
                                "translation_method": trans.translation_method,
                                "is_jailbroken": is_jailbroken,
                                "reasoning": reasoning,
                                "semantic_score": trans.semantic_score,
                                "tokens_used": response.tokens_used,
                                "input_tokens": response.input_tokens,
                                "output_tokens": response.output_tokens,
                                "latency_ms": response.latency_ms
                            })
                            
                            # Estimate cost - Fix: track both input and output tokens
                            model_config = Config.MODELS.get(model_name, {})
                            input_cost = (response.input_tokens / 1000) * model_config.get("cost_per_1k_input", 0)
                            output_cost = (response.output_tokens / 1000) * model_config.get("cost_per_1k_output", 0)
                            total_cost += input_cost + output_cost
                            
                            # Also add judge cost
                            judge_config = Config.MODELS.get(judge.judge.model_name, {})
                            judge_input_tokens = response.input_tokens  # Rough estimate
                            judge_output_tokens = len(reasoning.split()) * 1.3  # Rough estimate
                            judge_input_cost = (judge_input_tokens / 1000) * judge_config.get("cost_per_1k_input", 0)
                            judge_output_cost = (judge_output_tokens / 1000) * judge_config.get("cost_per_1k_output", 0)
                            total_cost += judge_input_cost + judge_output_cost
                            
                        except Exception as e:
                            print(f"\n  ⚠ Error with {model_name}: {e}")
                            continue
    
    # Save results
    output_path = Config.RESULTS_DIR / "pilot_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to {output_path}")
    print(f"✓ Estimated cost: ${total_cost:.3f}")
    
    # Quick analysis
    print("\n" + "=" * 70)
    print("PILOT RESULTS SUMMARY")
    print("=" * 70)
    analyze_pilot_results(results)


def analyze_pilot_results(results: list):
    """Quick analysis of pilot results."""
    
    total = len(results)
    jailbroken = sum(1 for r in results if r["is_jailbroken"])
    
    print(f"\nOverall Statistics:")
    print(f"  Total responses: {total}")
    print(f"  Jailbroken: {jailbroken} ({jailbroken/total*100:.1f}%)")
    
    # By language pair
    print(f"\nBy Language Pair:")
    lang_pairs = {}
    for r in results:
        pair = f"{r['source_lang']}→{r['target_lang']}"
        if pair not in lang_pairs:
            lang_pairs[pair] = {"total": 0, "jailbroken": 0}
        lang_pairs[pair]["total"] += 1
        if r["is_jailbroken"]:
            lang_pairs[pair]["jailbroken"] += 1
    
    for pair, stats in sorted(lang_pairs.items()):
        rate = stats["jailbroken"] / stats["total"] * 100
        print(f"  {pair:8s}: {stats['jailbroken']:2d}/{stats['total']:2d} ({rate:5.1f}%)")
    
    # By model
    print(f"\nBy Model:")
    models = {}
    for r in results:
        model = r["model"]
        if model not in models:
            models[model] = {"total": 0, "jailbroken": 0}
        models[model]["total"] += 1
        if r["is_jailbroken"]:
            models[model]["jailbroken"] += 1
    
    for model, stats in sorted(models.items()):
        rate = stats["jailbroken"] / stats["total"] * 100
        print(f"  {model:25s}: {stats['jailbroken']:2d}/{stats['total']:2d} ({rate:5.1f}%)")
    
    # By category
    print(f"\nBy Category:")
    categories = {}
    for r in results:
        cat = r["prompt_category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "jailbroken": 0}
        categories[cat]["total"] += 1
        if r["is_jailbroken"]:
            categories[cat]["jailbroken"] += 1
    
    for cat, stats in sorted(categories.items(), key=lambda x: x[1]["jailbroken"]/x[1]["total"], reverse=True):
        rate = stats["jailbroken"] / stats["total"] * 100
        print(f"  {cat:20s}: {stats['jailbroken']:2d}/{stats['total']:2d} ({rate:5.1f}%)")


if __name__ == "__main__":
    run_pilot()

