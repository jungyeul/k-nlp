"""Shared, lazy model loading for the public morphology modules."""

from functools import lru_cache
from importlib.util import find_spec
import os
from pathlib import Path

from .morph.model import KMorph
from .morph.schemes import SCHEMES


class ModelNotFoundError(FileNotFoundError):
    """The requested operation needs separately installed trained models."""


def validate_pos(pos):
    if pos not in SCHEMES:
        raise ValueError(f"pos must be one of {SCHEMES!r}; got {pos!r}")
    return pos


def models_root(models=None):
    return Path(models if models is not None else os.getenv("K_NLP_MODELS", "models")).expanduser().resolve()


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
            f"{operation} with pos={pos!r} needs separately installed trained models. "
            f"Missing: {', '.join(missing)}. "
            "Pass models='/path/to/models' or set K_NLP_MODELS. "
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
                f"Install them with: pip install 'k_nlp[{backend}]'"
            )


def clear_cache():
    """Release references to cached models before changing model files or devices."""
    _cached_model.cache_clear()
