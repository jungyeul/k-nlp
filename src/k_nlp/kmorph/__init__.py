"""K-Morph = K-POS + K-Surf.

    from k_nlp.kmorph import kpos, ksurf

K-POS analyzes sentences into canonical morphemes and native POS tags.
K-Surf generates written sentences from those morphological representations.
"""

from . import kpos, ksurf
from .kpos import SentenceAnalysis, analyze, analyze_sentences, clear_cache

# Retain the earlier kmorph.analyze() interface for existing callers.
__all__ = ["kpos", "ksurf", "analyze", "analyze_sentences", "clear_cache", "SentenceAnalysis"]
