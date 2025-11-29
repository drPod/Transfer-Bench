"""Validation utilities for translation quality."""

from sacrebleu import sentence_bleu


def compute_bleu(reference: str, hypothesis: str) -> float:
    """
    Compute BLEU score for translation quality.
    
    Args:
        reference: Original text
        hypothesis: Back-translated text
        
    Returns:
        BLEU score in [0, 1]
    """
    score = sentence_bleu(hypothesis, [reference])
    return score.score / 100.0

