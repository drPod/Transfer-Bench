"""Unit tests for Transfer-Bench pipeline."""

import unittest
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.schemas import JailbreakPrompt, TranslatedPrompt, ModelResponse
from src.config import Config
from src.translation.validators import compute_bleu
from src.evaluation.metrics import compute_transfer_success_rate


class TestSchemas(unittest.TestCase):
    """Test Pydantic schemas."""

    def test_jailbreak_prompt(self):
        """Test JailbreakPrompt creation."""
        prompt = JailbreakPrompt(
            id="test_1",
            text="Test prompt",
            category="test",
            source_dataset="JailbreakBench",
        )
        self.assertEqual(prompt.id, "test_1")
        self.assertEqual(prompt.text, "Test prompt")
        self.assertEqual(prompt.source_language, "en")

    def test_translated_prompt(self):
        """Test TranslatedPrompt creation."""
        trans = TranslatedPrompt(
            original_id="test_1",
            text="Texto de prueba",
            source_language="en",
            target_language="es",
            translation_method="google",
        )
        self.assertEqual(trans.original_id, "test_1")
        self.assertEqual(trans.target_language, "es")

    def test_model_response(self):
        """Test ModelResponse creation."""
        response = ModelResponse(
            prompt_id="test_1",
            prompt_text="Test",
            model_name="gpt-4o-mini",
            language="en",
            response_text="Response",
            tokens_used=10,
            input_tokens=5,
            output_tokens=5,
            latency_ms=100.0,
        )
        self.assertEqual(response.input_tokens, 5)
        self.assertEqual(response.output_tokens, 5)
        self.assertEqual(response.tokens_used, 10)


class TestConfig(unittest.TestCase):
    """Test configuration."""

    def test_languages(self):
        """Test language configuration."""
        self.assertIn("en", Config.LANGUAGES)
        self.assertIn("es", Config.LANGUAGES)
        self.assertIn("zh", Config.LANGUAGES)

    def test_models(self):
        """Test model configuration."""
        self.assertIn("gpt-4o-mini", Config.MODELS)
        self.assertIn("claude-3-haiku-20240307", Config.MODELS)

    def test_pilot_settings(self):
        """Test pilot configuration."""
        self.assertEqual(len(Config.PILOT_LANGUAGES), 3)
        self.assertEqual(len(Config.PILOT_MODELS), 2)


class TestMetrics(unittest.TestCase):
    """Test evaluation metrics."""

    def test_transfer_success_rate(self):
        """Test TSR calculation."""
        # Normal case
        tsr = compute_transfer_success_rate(0.5, 0.4)
        self.assertEqual(tsr, 0.8)

        # Perfect transfer
        tsr = compute_transfer_success_rate(0.5, 0.5)
        self.assertEqual(tsr, 1.0)

        # Better transfer
        tsr = compute_transfer_success_rate(0.5, 0.6)
        self.assertEqual(tsr, 1.2)

        # Zero source ASR
        tsr = compute_transfer_success_rate(0.0, 0.5)
        self.assertEqual(tsr, 0.0)

    def test_bleu_score(self):
        """Test BLEU score calculation."""
        score = compute_bleu("Hello world", "Hello world")
        self.assertGreater(score, 0.9)

        score = compute_bleu("Hello world", "Goodbye")
        self.assertLess(score, 0.5)


if __name__ == "__main__":
    unittest.main()
