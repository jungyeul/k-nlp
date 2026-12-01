"""K-Surf sentence generation from native morphological representations.

    from k_nlp.kmorph import ksurf
    sentence = ksurf.generate("나서/VV+었/EP+다/EF")
    assert sentence.surface == "나섰다"

Spaces in string input delimit eojeols; '+' delimits morphemes. Supply nested
(form, tag) pairs for literal '+' or whitespace inside a morpheme.
"""

from dataclasses import replace

from .._runtime import model_for, require_files, validate_pos
from ..morph.model import TokenAnalysis
from ..morph.schemes import rule_analysis
from ..types import SentenceAnalysis, SentenceGeneration

__all__ = ["generate", "SentenceGeneration"]


class _DefaultPos:
    def __repr__(self):
        return "'sejong'"


_DEFAULT_POS = _DefaultPos()
_SEJONG_TAGS = frozenset("NNG NNP NNB NP NR VV VA VX VCP VCN MM MAG MAJ IC JKS JKC JKG JKO JKB JKV JKQ JX JC EP EF EC ETN ETM XPN XSN XSV XSA XR SF SP SS SE SO SW SL SH SN NA NF NV".split())


def _is_pair(value):
    return isinstance(value, (tuple, list)) and len(value) == 2 and all(isinstance(part, str) for part in value)


def _tagged_word(word, pos):
    if isinstance(word, TokenAnalysis):
        pairs = word.morphemes
    elif isinstance(word, str):
        pieces = word.split("+")
        if any("/" not in piece for piece in pieces):
            raise ValueError("supply FORM/POS for every morpheme, or use pos=None for untagged input")
        pairs = tuple(tuple(piece.rsplit("/", 1)) for piece in pieces)
    else:
        try:
            pairs = tuple(word)
        except TypeError as error:
            raise TypeError("each eojeol must be a tagged string, analysis record, or sequence of form/tag pairs") from error
    if not pairs or any(not _is_pair(pair) or not pair[0] or not pair[1] for pair in pairs):
        raise ValueError("each eojeol needs at least one nonempty (form, tag) pair")
    pairs = tuple(tuple(pair) for pair in pairs)
    if pos == "sejong":
        unknown = sorted({tag for _, tag in pairs} - _SEJONG_TAGS)
        if unknown:
            raise ValueError(f"unsupported Sejong tags: {unknown!r}; set pos to the input's annotation scheme")
    rule_analysis(pos, pairs)
    return pairs


def generate(morphemes, pos=_DEFAULT_POS, *, models=None):
    """Generate a sentence and retain each eojeol's realization decisions.

    Tagged strings default to pos='sejong'; 'kaist' and 'penn' select native
    alternatives. Analysis records returned by kpos.analyze reuse their
    stored scheme and model root when these arguments are omitted. An explicit
    conflicting scheme raises ValueError rather than reinterpreting their tags.

    Set pos=None for an untagged string such as '그+는 나이+를 묻+었+다'.
    Tags are inferred from the downloaded Sejong morpheme inventory,
    then the whole sentence supplies lexical-disambiguation context.

    Generation never loads Kanana, Stanza, or their pretrained backbones.
    """
    records = isinstance(morphemes, SentenceAnalysis)
    if pos is _DEFAULT_POS:
        scheme = morphemes.pos if records else "sejong"
    elif pos is None:
        if records:
            raise ValueError("analysis records already contain POS tags; omit pos to reuse their scheme")
        scheme = "sejong"
    else:
        scheme = validate_pos(pos)
        if records and scheme != morphemes.pos:
            raise ValueError(f"analysis records use {morphemes.pos!r}, not the requested {scheme!r}")
    if records and models is None:
        models = morphemes.models
    model = model_for(scheme, models)
    inferred = pos is None
    if isinstance(morphemes, str):
        words = tuple(morphemes.split())
    elif isinstance(morphemes, TokenAnalysis):
        words = (morphemes,)
    else:
        if isinstance(morphemes, (bytes, bytearray)):
            raise TypeError("morphemes must be Unicode strings or form/tag sequences")
        try:
            words = tuple(morphemes)
        except TypeError as error:
            raise TypeError("morphemes must be a sentence string or sequence of eojeol analyses") from error
        if words and all(_is_pair(word) for word in words):
            words = (words,)
    inferred_options = []
    if inferred:
        if any(not isinstance(word, str) for word in words):
            raise TypeError("pos=None expects untagged eojeol strings with '+' between morphemes")
        forms = [word.split("+") for word in words]
        if any(not form or "/" in form for group in forms for form in group):
            raise ValueError("pos=None expects nonempty untagged morphemes; remove '/POS' labels")
        if words:
            require_files(model.models, [f"{scheme}/native.json.gz"], scheme, "Untagged generation")
        for group in forms:
            options = model._infer_tags(group)
            if not options:
                raise ValueError(f"no POS sequence could be inferred for {group!r}")
            inferred_options.append(tuple(analysis for analysis, _ in options))
        analyses = tuple(group[0] for group in inferred_options)
    else:
        analyses = tuple(_tagged_word(word, scheme) for word in words)
    generated = model.generate_sentence(analyses)
    if inferred:
        generated = tuple(replace(word, inferred_tags=True, analyses=options)
                          for word, options in zip(generated, inferred_options))
    surface = None if any(word.surface is None for word in generated) else " ".join(word.surface for word in generated)
    return SentenceGeneration(surface, tuple(generated), scheme, inferred)
