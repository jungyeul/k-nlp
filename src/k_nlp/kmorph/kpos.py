"""K-POS morphological analysis with native Sejong, KAIST, or Penn tags.

    from k_nlp.kmorph import kpos
    analyses = kpos.analyze("그는 학교에 갔다.")

The rules backend is the lightweight default. Kanana and Stanza are optional
backends and need their own trained checkpoints and dependencies.
"""

from .._runtime import clear_cache, model_for, models_root, require_analysis_models
from ..types import SentenceAnalysis

__all__ = ["analyze", "analyze_sentences", "clear_cache", "SentenceAnalysis"]


def _text_input(text):
    if isinstance(text, str):
        return text
    if isinstance(text, (bytes, bytearray)):
        raise TypeError("text must be a Unicode sentence or a sequence of eojeol strings")
    try:
        words = tuple(text)
    except TypeError as error:
        raise TypeError("text must be a sentence or a sequence of eojeol strings") from error
    if any(not isinstance(word, str) or not word or any(char.isspace() for char in word) for word in words):
        raise ValueError("each supplied eojeol must be a nonempty string without whitespace")
    return words


def analyze(text, pos="sejong", *, backend="rules", models=None, device=None):
    """Analyze one sentence; Sejong is the default native POS scheme.

    pos: 'sejong', 'kaist', or 'penn'.
    backend: 'rules' (default), 'kanana', or 'stanza'.
    models: root containing trained model directories. If omitted, K_NLP_MODELS
        is used, followed by the user cache populated by k_nlp.download().
    device: optional device understood by the selected neural backend.

    Strings use whitespace eojeol boundaries with the rules/Kanana backends.
    Supplying an eojeol sequence preserves its boundaries with every backend.
    Stanza processes raw strings with its trained tokenizer.
    """
    model = model_for(pos, models, backend, device)
    source = _text_input(text)
    if not source or isinstance(source, str) and not source.strip():
        return SentenceAnalysis((), pos, backend, models_root(models))
    require_analysis_models(model)
    words = tuple(model.analyze(source))
    return SentenceAnalysis(words, pos, backend, models_root(models))


def analyze_sentences(text, pos="sejong", *, backend="stanza", models=None, device=None):
    """Predict sentence boundaries with Stanza and analyze each sentence."""
    if backend != "stanza":
        raise ValueError("sentence boundary prediction requires backend='stanza'")
    if not isinstance(text, str):
        raise TypeError("sentence boundary prediction requires a Unicode string")
    model = model_for(pos, models, backend, device)
    if not text.strip():
        return ()
    require_analysis_models(model)
    return tuple(SentenceAnalysis(tuple(words), pos, backend, models_root(models))
                 for words in model.analyze_sentences(text))
