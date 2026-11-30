"""Deterministic realization: a morpheme sequence in, one surface eojeol out.

This is the layer measured by `src/analysis/score_eojeol_direct.py`. It takes
no sentence context and performs no disambiguation; that lives in
`ksurf.disambiguate`.
"""

from __future__ import annotations

import unicodedata
from typing import Sequence

from .rules import realize as _rules
from .types import Morpheme

# Morphemes that carry no surface material.
CONTROL_MORPHS = frozenset({"NULL", "ADD"})


def _surface_morphemes(morphemes: Sequence[Morpheme]) -> list[Morpheme]:
    return [m for m in morphemes if m.form and m.form not in CONTROL_MORPHS]


def _nfc(surface: str) -> str:
    """Compose the surface into NFC.

    Analyzers such as Kiwi emit conjoining jamo (ᆫ U+11AB); the rules compose
    those into syllables but a leftover unattached jamo would otherwise survive
    as an isolated character. NFC yields the same syllables regardless of the
    jamo form the caller used.
    """
    return unicodedata.normalize("NFC", surface)


def realize(morphemes: Sequence[Morpheme], *, stem_override: str | None = None) -> str:
    """Return the surface eojeol for one morpheme sequence.

    `stem_override` replaces the first morpheme's form before the rules run.
    Disambiguation uses it to realize a reading whose lexical stem differs from
    the annotated one (걷 as 걷다 'collect' vs 걷다 'walk' share a spelling, but
    the ㄷ-irregular reading is realized from a stem marked as such).
    """
    parts = _surface_morphemes(morphemes)
    if not parts:
        return ""
    forms = [m.form for m in parts]
    if stem_override is not None:
        forms = [stem_override] + forms[1:]
    tags = [m.pos for m in parts]

    token = _rules.check_jaum_token("".join(forms))
    return _nfc(_rules.realize_with_parts(token, "+".join(tags), forms))


def realize_from_strings(mor: str, pos: str) -> str:
    """Convenience wrapper over `+`-joined CMOR/CPOS strings."""
    return realize(Morpheme.parse(mor, pos))


class UnsupportedRealizationClass(NotImplementedError):
    """The rules cannot yet realize the requested inflection class."""


# Which lexical set each class is driven by. The rules match these by suffix,
# so forcing a class means editing set membership for the stem in question.
_IRREGULAR_SETS = {
    "digeut_irregular": "D_IRREGULAR_STEMS",
    "bieup_irregular": "B_IRREGULAR_U_STEMS",
    "reu_irregular": "REU_IRREGULAR_STEMS",
    "reo_irregular": "REO_IRREGULAR_STEMS",
    "sieut_irregular": "S_IRREGULAR_STEMS",
    "hieut_irregular": "H_IRREGULAR_STEMS",
}
# Sets that pull a stem back out of an irregular class.
_REGULAR_EXCEPTIONS = ("B_REGULAR_EXCEPT_STEMS", "REU_REGULAR_EXCEPT_STEMS")

SUPPORTED_REALIZATION_CLASSES = frozenset(_IRREGULAR_SETS) | {"regular"}


def realize_as(morphemes: Sequence[Morpheme], realization_class: str) -> str:
    """Realize a morpheme sequence under an explicitly chosen inflection class.

    The rules key irregular conjugation off lexical stem sets, which is exactly
    what a homonym pair cannot settle on its own: 걷다 'walk' is ㄷ-irregular and
    걷다 'collect' is regular, but they are the same string. Disambiguation
    picks the class, and this applies it.

    Implemented by swapping set membership around the call. The rules will grow
    an explicit class parameter later; until then this keeps the mechanism in
    one place instead of scattering it through the disambiguator.
    """
    if realization_class not in SUPPORTED_REALIZATION_CLASSES:
        raise UnsupportedRealizationClass(
            f"{realization_class!r} is not implemented in the rules yet "
            f"(have: {', '.join(sorted(SUPPORTED_REALIZATION_CLASSES))})"
        )

    parts = _surface_morphemes(morphemes)
    if not parts:
        return ""
    stem = parts[0].form

    names = list(_IRREGULAR_SETS.values()) + list(_REGULAR_EXCEPTIONS)
    saved = {name: set(getattr(_rules, name)) for name in names}
    try:
        for name in _IRREGULAR_SETS.values():
            getattr(_rules, name).discard(stem)
        for name in _REGULAR_EXCEPTIONS:
            getattr(_rules, name).discard(stem)
        if realization_class == "regular":
            for name in _REGULAR_EXCEPTIONS:
                getattr(_rules, name).add(stem)
        else:
            getattr(_rules, _IRREGULAR_SETS[realization_class]).add(stem)
        return realize(parts)
    finally:
        for name, contents in saved.items():
            target = getattr(_rules, name)
            target.clear()
            target.update(contents)
