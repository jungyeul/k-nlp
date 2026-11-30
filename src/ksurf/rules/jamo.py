"""Jamo-level primitives for Hangul syllable composition and decomposition.

Standard Unicode Hangul arithmetic: a precomposed syllable (U+AC00..U+D7A3) is

    U+AC00 + onset * 588 + vowel * 28 + coda

over the jamo tables below. These helpers compose and decompose syllables and
fold a trailing conjoining jamo back onto the previous syllable, since the
analyzer emits some endings (ㄴ, ㄹ, ...) as bare jamo (`가 + ㅆ + 다`).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

_SYLLABLE_BEGIN, _SYLLABLE_END = 0xAC00, 0xD7A3
_JAUM_BEGIN, _JAUM_END = 0x3131, 0x314E  # compatibility jamo consonants ㄱ..ㅎ
_MOUM_BEGIN, _MOUM_END = 0x314F, 0x3163  # compatibility jamo vowels ㅏ..ㅣ
_ONSET_STRIDE = 588
_VOWEL_STRIDE = 28

chosung_list = ['ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ',
                'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']

jungsung_list = ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ',
                 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ']

jongsung_list = [' ', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ',
                 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ',
                 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']

jaum_list = ['ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㄺ',
             'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅄ',
             'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']

moum_list = ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ',
             'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ']


def character_is_korean(c: str) -> bool:
    """True for a precomposed syllable or a compatibility-jamo consonant/vowel."""
    i = ord(c)
    return (_SYLLABLE_BEGIN <= i <= _SYLLABLE_END
            or _JAUM_BEGIN <= i <= _JAUM_END
            or _MOUM_BEGIN <= i <= _MOUM_END)


def is_jaum(c: str) -> bool:
    """True for a bare consonant jamo (ㄱ..ㅎ, including clusters like ㄳ)."""
    return c in jaum_list


def compose(chosung: str, jungsung: str, jongsung: str) -> str:
    """Build a syllable from (onset, vowel, coda); coda is ' ' when absent."""
    return chr(_SYLLABLE_BEGIN
               + _ONSET_STRIDE * chosung_list.index(chosung)
               + _VOWEL_STRIDE * jungsung_list.index(jungsung)
               + jongsung_list.index(jongsung))


def decompose(c: str):
    """Split into (onset, vowel, coda). A bare jamo keeps its slot; a run of
    characters returns a list of triples; non-Hangul yields ('', '', '')."""
    if len(c) > 1:
        return [decompose(d) for d in c]
    if not character_is_korean(c):
        return ('', '', '')
    i = ord(c)
    if _JAUM_BEGIN <= i <= _JAUM_END:
        return (c, ' ', ' ')
    if _MOUM_BEGIN <= i <= _MOUM_END:
        return (' ', c, ' ')
    i -= _SYLLABLE_BEGIN
    cho, rem = divmod(i, _ONSET_STRIDE)
    jung, jong = divmod(rem, _VOWEL_STRIDE)
    return (chosung_list[cho], jungsung_list[jung], jongsung_list[jong])


def merge_jaum_token(i: int, tok: str) -> str:
    """Attach the bare jamo at position `i` as the coda of the previous syllable
    (가 + ㅆ -> 갔). Left unchanged if the previous character cannot host a coda."""
    cho, jung, jong = decompose(tok[i - 1])
    if not cho or not jung:
        return tok
    return tok[:i - 1] + compose(cho, jung, tok[i]) + tok[i + 1:]


def check_jaum_token(tok: str) -> str:
    """Fold every trailing conjoining jamo onto its preceding syllable
    (일하 + ㄴ -> 일한). Idempotent on already-composed text."""
    if not tok:
        return tok
    for i, t in enumerate(tok):
        if is_jaum(t) and i != 0 and len(tok) > 1:
            merged = merge_jaum_token(i, tok)
            if merged != tok:
                return check_jaum_token(merged)
    return tok


def merge_two_token(left: str, right: str) -> Tuple[str, Optional[str]]:
    """Join `right` onto `left` when `right` starts with a bare consonant jamo,
    reusing it as `left`'s coda; otherwise return the pair unchanged."""
    if is_jaum(right[0]):
        cho, jung, _ = decompose(left[-1])
        return left[:-1] + compose(cho, jung, right[0]) + right[1:], None
    return left, right
