"""K-NLP Korean language processing.

    from k_nlp import kmorph, ksurf

The KMorph class remains available for compatibility and explicit model
instances. The public modules expose sentence analysis and generation.
"""

from ._version import __version__
from . import kmorph, ksurf
from .morph import KMorph
from .types import SentenceAnalysis, SentenceGeneration
from ._runtime import ModelNotFoundError
from .downloads import download, ModelDownloadError

__all__ = ["download", "ModelDownloadError", "kmorph", "ksurf", "KMorph", "SentenceAnalysis", "SentenceGeneration", "ModelNotFoundError", "__version__"]
