"""Shared, lazy model loading for the public morphology modules."""

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

from .morph.model import KMorph
from .morph.schemes import SCHEMES
from ._model_paths import models_root


class ModelNotFoundError(FileNotFoundError):
    """The requested operation needs downloaded or explicitly supplied models."""


def validate_pos(pos):
    if pos not in SCHEMES:
        raise ValueError(f"pos must be one of {SCHEMES!r}; got {pos!r}")
    return pos



@lru_cache(maxsize=3)
def _cached_model(pos, models, backend, device):
    return KMorph(pos, models=models, backend=backend, device=device)


def model_for(pos, models=None, backend="rules", device=None):
    validate_pos(pos)
    if backend not in {"rules", "kanana", "stanza"}:
        raise ValueError("backend must be 'rules', 'kanana', or 'stanza'")
    return _cached_model(pos, str(models_root(models)), backend, device)


def require_files(root, paths, pos, operation):
    missing = [str(root / path) for path in paths if not (root / path).is_file()]
    if missing:
        raise ModelNotFoundError(
            f"{operation} with pos={pos!r} needs model resources. "
            f"Missing: {', '.join(missing)}. "
            "Run k_nlp.download() once, or pass models='/path/to/models' or set K_NLP_MODELS. "
            "See docs/models.md for the model layout and training commands."
        )


def require_analysis_models(model):
    root, pos, backend = model.models, model.scheme, model.backend
    if backend in {"rules", "kanana"}:
        paths = [f"{pos}/{name}.json.gz" for name in ("native", "counts", "upos")]
        if backend == "kanana":
            paths.extend(f"kanana/{pos}/{name}" for name in ("config.json", "calibration.json", "adapter.pt"))
    else:
        paths = [f"stanza/{pos}/config.json", f"stanza/{pos}/morphemes.json.gz"]
    require_files(root, paths, pos, "Morphological analysis")
    if backend != "rules":
        names = ("torch", "transformers", "huggingface_hub") if backend == "kanana" else ("stanza", "torch", "transformers")
        missing = [name for name in names if find_spec(name) is None]
        if missing:
            raise ImportError(
                f"The {backend!r} backend needs optional dependencies ({', '.join(missing)}). "
                f"Install them with: pip install 'korean_nlp[{backend}]'"
            )


def clear_cache():
    """Release references to cached models before changing model files or devices."""
    _cached_model.cache_clear()
