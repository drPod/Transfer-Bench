"""Translation module for cross-lingual jailbreak transfer."""

from .translator import MultiStrategyTranslator
from .validators import compute_bleu

__all__ = ["MultiStrategyTranslator", "compute_bleu"]

