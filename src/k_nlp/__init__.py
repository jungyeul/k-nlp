"""K-NLP Korean language processing.

    from k_nlp.kmorph import kpos, ksurf

The KMorph class remains available for compatibility and explicit model
instances. K-Morph groups the kpos analysis and ksurf generation modules. Earlier
top-level generation imports remain available for compatibility.
"""

from ._version import __version__
from . import kmorph, ksurf
from .morph import KMorph
from .types import SentenceAnalysis, SentenceGeneration
from ._runtime import ModelNotFoundError
from .downloads import download, ModelDownloadError

__all__ = ["download", "ModelDownloadError", "kmorph", "ksurf", "KMorph", "SentenceAnalysis", "SentenceGeneration", "ModelNotFoundError", "__version__"]
