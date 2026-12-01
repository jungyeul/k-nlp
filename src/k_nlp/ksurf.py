"""Compatibility import for K-Surf.

Use ``from k_nlp.kmorph import ksurf`` for the current public hierarchy.
"""

from .kmorph.ksurf import SentenceGeneration, generate

__all__ = ["generate", "SentenceGeneration"]
