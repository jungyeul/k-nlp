"""K-SURF — Korean surface-form restoration from canonical morphemes.

Restores the orthographic eojeol that a morpheme sequence and its POS labels
spell out. Contractions, stem alternations, irregular conjugation and
orthographic adjustment all intervene, so the surface is not a concatenation.

    >>> from ksurf import restore
    >>> restore(morphemes=[("걷", "VV"), ("어", "EC")],
    ...         arguments=["길"]).as_dict()["surface"]
    '걸어'

A handful of predicates share a canonical form but inflect differently
(걷다 'walk' is ㄷ-irregular, 걷다 'collect' is regular). Those are resolved
from the predicate's arguments and the rest of the sentence; when the evidence
does not separate them the result is marked `ambiguous` and no surface is
chosen.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from . import accepted, disambiguate, engine, labeling, lexicon, variants
from .context import Context, arguments_for, context_for, realization_context
from .types import (
    AMBIGUOUS,
    RESOLVED,
    Argument,
    Morpheme,
    Reading,
    RestoreResult,
)

__all__ = [
    "restore",
    "restore_sentence",
    "Argument",
    "Morpheme",
    "Reading",
    "RestoreResult",
    "AMBIGUOUS",
    "RESOLVED",
]

__version__ = "0.1.0"


def _as_morphemes(morphemes: Iterable) -> tuple[Morpheme, ...]:
    out = []
    for item in morphemes:
        if isinstance(item, Morpheme):
            out.append(item)
        else:
            form, pos = item
            out.append(Morpheme(form, pos))
    return tuple(out)


def _as_arguments(arguments: Iterable) -> tuple[Argument, ...]:
    out = []
    for item in arguments or ():
        if isinstance(item, Argument):
            out.append(item)
        elif isinstance(item, str):
            out.append(Argument(item))
        else:
            fields = list(item)
            if not 1 <= len(fields) <= 2:
                raise ValueError(f"an argument is a head or a (head, case) pair: {item!r}")
            out.append(Argument(*fields))
    return tuple(out)


def restore(
    morphemes: Sequence,
    arguments: Sequence = (),
    *,
    context: Context | None = None,
) -> RestoreResult:
    """Restore one eojeol.

    `morphemes` is a sequence of (form, POS) pairs or `Morpheme`s.
    `arguments` are the predicate's arguments, used only when the stem is
    lexically ambiguous; each is a head string or a (head, case) pair.
    `context` is the eojeol's sentence (`ksurf.context.context_for`); it
    supplies the arguments when none are given, and the sentence cues.
    An ambiguity the evidence does not resolve yields `surface=None`, with the
    competing readings in `readings`.
    """
    morphs = _as_morphemes(morphemes)
    args = _as_arguments(arguments)
    if context is not None and not args:
        args = context.arguments

    status, readings, chosen, explanation = disambiguate.analyze(morphs, args, context)

    if chosen is not None and chosen.surface:
        surface: str | None = chosen.surface
    elif status == AMBIGUOUS:
        # the sense stays open, but readings that realize alike (이르+ㄹ ->
        # 이를 either way) still fix the surface
        forms = {r.surface for r in readings if r.surface}
        surface = forms.pop() if len(forms) == 1 else None
    else:
        surface = engine.realize(morphs)

    # A semantic split must be decided, not hedged: the competing readings stay
    # visible in `readings`, but only spelling variants of the *chosen* reading
    # are acceptable alternatives. 이르렀다 and 일렀다 are different words, not
    # variants of one another.
    competing = {r.surface for r in readings if r.surface and r.surface != surface}
    others: list = []
    if surface:
        for form in sorted(accepted.forms_for(morphs, surface)):
            if form != surface and form not in competing:
                others.append(form)
    return RestoreResult(
        surface=surface,
        alternatives=tuple(others),
        status=status,
        lexeme=chosen.lexeme if chosen else "",
        realization_class=chosen.realization_class if chosen else "",
        explanation=explanation,
        readings=readings,
        provenance=chosen.provenance if chosen else "",
    )


def restore_sentence(eojeols: Sequence, *, lexical_evidence=None) -> str:
    """Restore a whole analyzed sentence to its surface string.

    `eojeols` is a sequence of eojeols, each a sequence of (form, POS) pairs
    just like `restore` takes — e.g. `[("나", "NP"), ("는", "JX")]`. Every eojeol
    is restored using its sentence as the context that resolves lexically
    ambiguous stems, and the results are joined with spaces. An eojeol left
    ambiguous is written with its candidate surfaces joined by `/` (걷어/걸어).
    """
    parsed = [_as_morphemes(e) for e in eojeols]
    surfaces = [engine.realize(e) for e in parsed]
    words = []
    for i, e in enumerate(parsed):
        ctx = None
        if disambiguate.needs_context(e):
            ctx = realization_context(parsed, i, surfaces, lexical_evidence)
        r = restore(e, context=ctx)
        if r.surface is None:
            words.append("/".join(dict.fromkeys(rd.surface for rd in r.readings if rd.surface)))
        else:
            words.append(r.surface)
    return " ".join(words)
