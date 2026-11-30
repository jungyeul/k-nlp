"""Model paths shared by the downloader and inference APIs."""

import os
from pathlib import Path


def models_root(models=None):
    if models is not None:
        return Path(models).expanduser().resolve()
    configured = os.getenv("K_NLP_MODELS")
    if configured:
        return Path(configured).expanduser().resolve()
    home = Path(os.getenv("K_NLP_HOME", str(Path.home() / ".cache" / "k_nlp"))).expanduser()
    return (home / "models").resolve()
