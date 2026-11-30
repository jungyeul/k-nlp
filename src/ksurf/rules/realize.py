#!/usr/bin/env python3
"""This project's Korean surface-realization rules.

Built on the jamo-level primitives in `jamo` (compose/decompose and conjoining-
jamo folding); every alternation rule lives here.
"""

from .jamo import (
    compose,
    check_jaum_token as _check_jaum_token,
    decompose,
    is_jaum,
    merge_two_token,
)

POSITIVE_VOWELS = {"ㅏ", "ㅑ", "ㅗ", "ㅛ", "ㅘ", "ㅙ", "ㅚ"}
# Sample-focused lexical sets for ㄷ irregular handling.
# Note: "묻다" and "걷다" are lexically ambiguous in usage.
# We keep them in the irregular set to follow the target reconstruction priority.
D_IRREGULAR_STEMS = {"듣", "걷", "묻", "싣", "깨닫", "붇", "눋", "겯", "일컫"}
# Context-only ㄷ irregular stems. For example, 닫다 is regular in many forms
# but appears as irregular in lexicalized patterns like 달아나다.
D_IRREGULAR_CONTEXT_STEMS = {"닫"}
# For selected ㄷ stems, -이 suffix derivation is rendered as ...리...
# Examples: 듣+이+는 -> 들리는, 싣+이+ㄴ -> 실린
D_IRREGULAR_LI_STEMS = {"듣", "싣", "붇", "닫"}
# Sample-focused lexical set for ㅅ irregular handling.
# Not every ㅅ-final stem is irregular, so keep this explicit.
S_IRREGULAR_STEMS = {"낫", "짓", "붓", "젓", "잇", "긋", "잣"}
# Sample-focused suffix set for ㅂ irregular handling.
# These are matched by prefix.endswith(...), so entries act like *suffix patterns:
#   *춥, *덥, *렵, *쉽, *맙, *깝, *겁, *롭, *럽
# plus common explicit tails needed in our data (e.g., 아름답/귀엽/맵).
B_IRREGULAR_U_STEMS = {"춥", "덥", "렵", "쉽", "맙", "깝", "겁", "롭", "럽", "답", "엽", "맵", "둡", "섭", "껍", "볍", "갑", "랍", "눕", "줍", "우습", "여쭙", "밉", "그립"}
# Stems that end with one of the patterns above but conjugate regularly.
# 수줍다 keeps its ㅂ (수줍은), unlike 줍다 (주워).
B_REGULAR_EXCEPT_STEMS = {"수줍"}
B_IRREGULAR_O_STEMS = {"돕", "곱"}
# Sample-focused lexical sets for ㅎ irregular handling.
# Harmony group: ㅏㅎ/ㅓㅎ(+옇) + 아/어 -> 애/에(예)
# Broken-harmony lexical exceptions that still use 애-series.
H_IRREGULAR_HARMONY_STEMS = {
    "파랗", "시퍼렇", "누렇", "시커멓", "뿌옇",
    "노랗", "빨갛", "하얗", "까맣", "동그랗", "커다랗", "조그맣", "쪼끄맣", "새카맣",
}
H_IRREGULAR_AE_EXCEPT_STEMS = {"그렇", "이렇", "저렇", "어떻", "아무렇"}
H_IRREGULAR_STEMS = H_IRREGULAR_HARMONY_STEMS | H_IRREGULAR_AE_EXCEPT_STEMS
# Sample-focused lexical set for 르 irregular handling.
# This is intentionally explicit to avoid over-applying to 러-irregular/regular 르 stems.
# Stems that end with a listed 르 stem but are not 르-irregular.
# 다다르다 conjugates regularly (다다랐지만), not 다달랐지만.
REU_REGULAR_EXCEPT_STEMS = {"다다르"}
# 러 불규칙 (이르다(至), 푸르다, 누르다(黃)): the ending's 어 becomes 러 and the
# stem keeps its 르 (이르+어 -> 이르러). Empty by default — the corpus annotation
# cannot distinguish 이르다(至) from 이르다(謂), so membership is injected per
# reading by engine.realize_as via the ambiguity inventory.
REO_IRREGULAR_STEMS: set = set()
REU_IRREGULAR_STEMS = {
    "가르",
    "나르",
    "다르",
    "마르",
    "바르",
    "빠르",
    "사르",
    "자르",
    "거르",
    "너르",
    "벼르",
    "고르",
    "도르",
    "모르",
    "오르",
    "조르",
    "구르",
    "누르",
    "두르",
    "무르",
    "부르",
    "그르",
    "흐르",
    "기르",
    "이르",
    "지르",
    "찌르",
    "가파르",
    "거스르",
    "게으르",
    "마무르",
    "머무르",
    "주무르",
    "추스르",
    "서투르",
}


def check_jaum_token(tok: str) -> str:
    """
    Wrapper of the jamo merge with a safety fix:
    when a bare final ㄹ follows a syllable with jongseong ㅆ,
    keep it as 을 instead of overwriting previous jongseong.

    Example:
      되었ㄹ -> 되었을   (not 되얼)

    Also protect ㅂ-final + bare ㄴ/ㄹ/ㅁ from destructive jaum merge:
      어렵ㄴ -> 어렵은 (then ㅂ irregular -> 어려운)
      어렵ㄹ -> 어렵을 (then ㅂ irregular -> 어려울)
      아름답ㅁ -> 아름답음 (then ㅂ irregular -> 아름다움)
    """
    if not tok:
        return tok

    # Codas whose own rule consumes the bare jamo: ㄹ-drop writes 만들+ㄴ -> 만든
    # and ㅎ-irregular writes 그렇+ㄹ -> 그럴, both via the destructive merge.
    # Every other coda takes the mediating vowel (잇+ㄴ -> 잇은 -> 이은, 붉+ㄴ ->
    # 붉은, 어렵+ㄴ -> 어렵은 -> 어려운); overwriting it would eat the coda
    # (잇+ㄴ -> 인, 붉+ㄴ -> 분).
    MEDIAL = {"ㄴ": "은", "ㄹ": "을", "ㅁ": "음"}
    chars = list(tok)
    for i in range(1, len(chars)):
        p_cho, _p_jung, p_jong = decompose(chars[i - 1])
        if not p_cho or p_jong == " ":
            continue
        if chars[i] in MEDIAL and p_jong not in {"ㄹ", "ㅎ"}:
            # 무엇/것 + bare ㄴ/ㄹ contract lexically — the ㅅ drops into
            # 무얼/걸/건 (것+ㄴ -> 건, 무엇+ㄹ -> 무얼 -> 뭘), so the destructive
            # merge is the correct path there.
            if chars[i] in {"ㄴ", "ㄹ"} and "".join(chars[:i]).endswith(("무엇", "것")):
                continue
            chars[i] = MEDIAL[chars[i]]
        # ㅆ + bare ㅂ in formal endings surfaces as ...습니다:
        #   하+았+ㅂ니다 -> 하았습니다 -> 했습니다, 있+ㅂ니다 -> 있습니다
        elif chars[i] == "ㅂ" and p_jong == "ㅆ":
            chars[i] = "습"

    return _check_jaum_token("".join(chars))


def rule_l_idiomatic(tok: str, pos_token: str = "") -> str:
    """
    Limited lexicalized ㄹ patterns (idiomatic/special cases).
    We keep this conservative to avoid overgeneralizing.

    Examples:
      달디 -> 다디
      잘디 -> 자디
      멀지않다 -> 머지않다
      말지못하다 -> 마지못하다
      말아/말아라/말아요 -> 마/마라/마요
      가늘다랗다 -> 가느다랗다
      멀다랗다 -> 머다랗다
      가물음 -> 가뭄
    """
    if not tok:
        return tok

    exact = {
        "달디": "다디",
        "잘디": "자디",
        "말아": "마",
        "말아라": "마라",
        "말아요": "마요",
        "가물음": "가뭄",
    }
    # 말+아 contracts only sentence-finally: 웃지 말+아+. -> 마. Continuations
    # keep 말아 (말+아서, 말+아야, 말+아+달+라고), so drop the 말아 family when
    # the eojeol carries no EF.
    if pos_token:
        tags = {t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"}
        if "EF" not in tags:
            exact = {k: v for k, v in exact.items() if not k.startswith("말아")}
    if tok in exact:
        return exact[tok]
    for src, dst in exact.items():
        if tok.startswith(src) and tok[len(src) :] and all(not ch.isalnum() for ch in tok[len(src) :]):
            return dst + tok[len(src) :]

    # 멀지않 -> 머지않 is deliberately absent. The corpus already separates the
    # two readings: 머지않다 'before long' is annotated as the single lexeme
    # 머지않(VA), while 멀+지+않 (VA+EC+VX) is compositional 'not far' and keeps
    # its ㄹ. Rewriting here would collapse the distinction the annotation makes.
    if tok.startswith("말지못"):
        return "마지못" + tok[len("말지못") :]
    if tok.startswith("가늘다랗"):
        return "가느다랗" + tok[len("가늘다랗") :]
    if tok.startswith("멀다랗"):
        return "머다랗" + tok[len("멀다랗") :]
    return tok


def _choose_harmony_vowel(tok: str, stem_idx: int) -> str:
    """
    Choose 아/어 by looking at the vowel of the syllable before the ㅡ-ending stem.
    Default is 어-group when there is no previous syllable.
    """
    if stem_idx <= 0:
        return "ㅓ"
    p_cho, p_jung, _ = decompose(tok[stem_idx - 1])
    if p_cho and p_jung in POSITIVE_VOWELS:
        return "ㅏ"
    return "ㅓ"


def _starts_with_vowel_syllable(ch: str) -> bool:
    cho, jung, _ = decompose(ch)
    return bool(cho) and bool(jung) and cho == "ㅇ"


def _pos_is_predicate_like(pos_token: str) -> bool:
    """
    Predicate (용언) check for eojeol-level POS sequence.
    Requires:
    - one lexical predicate stem-ish tag in {VV, VA, VX, XSV, XSA}
    - and one ending tag in {EP, EF, EC, ETN, ETM} (E*)

    Note:
    - Excludes nominal predicate constructions like NNG/NNP + VCP/VCN + EF
      (e.g., 프랑스어+이+다), so irregular conjugation rules are not applied
      inside noun stems.
    """
    if not pos_token:
        return True
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    if not tags:
        return True

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    has_pred = any(tag in pred_tags for tag in tags)
    has_ending = any(tag in {"EP", "EF", "EC", "ETN", "ETM"} for tag in tags)
    return has_pred and has_ending


def rule_l_drop(tok: str) -> str:
    """
    ㄹ 탈락 (나/보/시/오):
    Stem-final ㄹ drops before endings that start with:
    - ㄴ, ㅂ, ㅅ, 오
    Also handles common (으) variants:
    - -(으)ㄴ : ...ㄹ + 은 -> ...ㄴ
    - -(으)니까 / -(으)세요 : ...ㄹ + 으 + (니/세...) -> ... + (니/세...)

    Examples:
      살는 -> 사는
      알니까 -> 아니까
      열으세요 -> 여세요
      놀으니까 -> 노니까
      힘들은 -> 힘든
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            l_cho, l_jung, l_jong = decompose(left)
            if l_cho and l_jong == "ㄹ":
                n1 = tok[i + 1]
                n1_cho, n1_jung, n1_jong = decompose(n1)

                # Direct ㄴ/ㅂ/ㅅ/오 endings.
                if (
                    (n1_cho == "ㄴ" and (n1_jung == " " or n1 in {"는", "니", "냐", "네", "나"}))
                    or (n1_cho in {"ㅂ", "ㅅ"} and n1_jung == " ")
                    or (n1_cho == "ㅇ" and n1_jung == "ㅗ" and n1_jong == " ")
                ):
                    out.append(compose(l_cho, l_jung, " "))
                    i += 1
                    continue

                # -(으)ㄴ : 은(ㅇ+ㅡ+ㄴ) -> attach ㄴ to previous syllable
                if n1_cho == "ㅇ" and n1_jung == "ㅡ" and n1_jong == "ㄴ":
                    # Lexicalized exception: 알은척/알은체 keeps ㄹ and 으.
                    if tok[: i + 1].endswith("알") and i + 2 < len(tok) and tok[i + 2] in {"척", "체"}:
                        pass
                    else:
                        out.append(compose(l_cho, l_jung, "ㄴ"))
                        i += 2
                        continue

                # -(으)니까 / -(으)세요 : 으 + 니/세...
                if n1_cho == "ㅇ" and n1_jung == "ㅡ" and n1_jong == " " and i + 2 < len(tok):
                    n2_cho, _, _ = decompose(tok[i + 2])
                    if n2_cho in {"ㄴ", "ㅅ"}:
                        out.append(compose(l_cho, l_jung, " "))
                        i += 2
                        continue

        out.append(tok[i])
        i += 1

    return "".join(out)


def _drop_l_final(part: str) -> str:
    if not part:
        return part
    cho, jung, jong = decompose(part[-1])
    if cho and jong == "ㄹ":
        return part[:-1] + compose(cho, jung, " ")
    return part


def _replace_l_final_with_n(part: str) -> str:
    if not part:
        return part
    cho, jung, jong = decompose(part[-1])
    if cho and jong == "ㄹ":
        return part[:-1] + compose(cho, jung, "ㄴ")
    return part


def _replace_l_final_with_jong(part: str, jong: str) -> str:
    if not part:
        return part
    cho, jung, old_jong = decompose(part[-1])
    if cho and old_jong == "ㄹ":
        return part[:-1] + compose(cho, jung, jong)
    return part


def rule_l_drop_with_parts(tok: str, pos_token: str, morph_parts) -> str:
    """
    Morpheme-aware ㄹ 탈락.
    Apply to all predicate stems ending with ㄹ (regular ㄹ rule), while
    preserving non-ㄹ stems such as ㄷ-irregular sources (e.g., 듣+으+니).
    """
    if not tok or not morph_parts:
        return tok

    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    if len(parts) < 2:
        return tok
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"] if pos_token else []
    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    def _is_ending_like(tag: str, part: str) -> bool:
        return tag in ending_tags

    changed = False
    i = 0
    while i < len(parts) - 1:
        left = parts[i]
        right = parts[i + 1]
        if not left or not right:
            i += 1
            continue

        l_cho, _, l_jong = decompose(left[-1])
        if not l_cho or l_jong != "ㄹ":
            i += 1
            continue
        # Local POS gate: left must be predicate stem, right must be ending-like.
        if i >= len(tags) or tags[i] not in pred_tags:
            i += 1
            continue
        if i + 1 >= len(tags) or not _is_ending_like(tags[i + 1], right):
            i += 1
            continue

        r0 = right[0]
        r_cho, r_jung, r_jong = decompose(r0)
        r_is_n = r0 == "ㄴ" or r_cho == "ㄴ"
        r_is_b = r0 == "ㅂ" or r_cho == "ㅂ"
        r_is_s = r0 == "ㅅ" or r_cho == "ㅅ"
        r_is_o = r_cho == "ㅇ" and r_jung == "ㅗ" and r_jong == " "

        # Direct jamo endings: ...ㄹ + (ㄴ/ㅂ/ㅅ...)
        # Move the leading jamo to previous jongseong.
        if r0 in {"ㄴ", "ㅂ", "ㅅ"}:
            parts[i] = _replace_l_final_with_jong(left, r0)
            parts[i + 1] = right[1:]
            changed = True
            i += 1
            continue

        # Syllable endings: ...ㄹ + (ㄴ/ㅅ/오)-initial endings.
        # e.g., 놀+는 -> 노는, 팔+시+고 -> 파시고, 말+시+어요 -> 마시어요
        if (r_is_n and right.startswith(("느", "는", "니", "냐", "네", "나"))) or r_is_s or r_is_o:
            parts[i] = _drop_l_final(left)
            changed = True
            i += 1
            continue

        # -(으)ㄴ
        if right == "은":
            if left.endswith("알") and i + 2 < len(parts) and parts[i + 2] in {"척", "체"}:
                i += 1
                continue
            parts[i] = _replace_l_final_with_n(left)
            parts[i + 1] = ""
            changed = True
            i += 2
            continue

        # -(으)니까 / -(으)세요 and related 으-group endings.
        if right == "으" and i + 2 < len(parts):
            third = parts[i + 2]
            if third:
                if i + 2 >= len(tags) or not _is_ending_like(tags[i + 2], third):
                    i += 1
                    continue
                t0 = third[0]
                t_cho, t_jung, _ = decompose(t0)
                t_is_n = t0 == "ㄴ" or t_cho == "ㄴ"
                t_is_b = t0 == "ㅂ" or t_cho == "ㅂ"
                t_is_s = t0 == "ㅅ" or t_cho == "ㅅ"
                t_is_o = t_cho == "ㅇ" and t_jung == "ㅗ"
                # ...ㄹ + 으 + (ㄴ/ㅂ/ㅅ...) -> move jamo to previous jong.
                if t0 in {"ㄴ", "ㅂ", "ㅅ"}:
                    parts[i] = _replace_l_final_with_jong(left, t0)
                    parts[i + 1] = ""
                    parts[i + 2] = third[1:]
                    changed = True
                    i += 2
                    continue

                # ...ㄹ + 으 + 니/세/시/면/오...
                if t_is_n or t_is_o or third.startswith(("니", "세", "시", "면")):
                    parts[i] = _drop_l_final(left)
                    parts[i + 1] = ""
                    changed = True
                    i += 2
                    continue

        i += 1

    if not changed:
        return tok
    out = "".join(p for p in parts if p)
    if not out:
        return tok
    # Re-merge trailing bare jamo created by boundary edits
    # (e.g., 사시기ㄹ -> 사시길, 드시ㄴ -> 드신).
    return check_jaum_token(out)


def rule_d_irregular(tok: str) -> str:
    """
    ㄷ 불규칙 (sample-specific lexical rule):
    Final ㄷ becomes ㄹ before vowel-initial endings for listed stems.
    This includes regular vowel-start endings, 으-group mediating vowels,
    and selective -이 suffix derivation (...리...) for known stems.

    Examples:
      듣어요 -> 들어요
      걷어요 -> 걸어요
      싣어요 -> 실어요
      깨닫아요 -> 깨달아요
      묻어요 -> 물어요
      눋어요 -> 눌어요
      겯어요 -> 결어요
      일컫어요 -> 일컬어요
      듣으시고 -> 들으시고
      싣으면 -> 실으면
      듣이는 -> 들리는
      싣인 -> 실린

    Regular ㄷ stems (받/믿/얻...) are untouched unless added to the irregular set.
    닫다 is handled only in limited lexicalized contexts (e.g. 닫아나 -> 달아나).
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            right = tok[i + 1]
            l_cho, l_jung, l_jong = decompose(left)

            if l_cho and l_jong == "ㄷ" and _starts_with_vowel_syllable(right):
                prefix = tok[: i + 1]
                is_main_irregular = any(prefix.endswith(stem) for stem in D_IRREGULAR_STEMS)

                # Context-only handling for lexicalized 닫- patterns. The
                # following 나 may already carry a merged ending (닫아났다,
                # 닫아난), so match on its 초성/중성, not the bare syllable.
                is_context_irregular = False
                if any(prefix.endswith(stem) for stem in D_IRREGULAR_CONTEXT_STEMS) and i + 2 < len(tok):
                    n_cho, n_jung, _n_jong = decompose(tok[i + 2])
                    if right in {"아", "어"} and n_cho == "ㄴ" and n_jung == "ㅏ":
                        is_context_irregular = True

                if is_main_irregular or is_context_irregular:
                    # For selected stems, derivational -이 is rendered as ...리...
                    # e.g., 듣이네 -> 들리네, 싣인 -> 실린
                    r_cho, r_jung, r_jong = decompose(right)
                    if (
                        r_cho == "ㅇ"
                        and r_jung == "ㅣ"
                        and any(prefix.endswith(stem) for stem in D_IRREGULAR_LI_STEMS)
                    ):
                        out.append(compose(l_cho, l_jung, "ㄹ"))
                        out.append(compose("ㄹ", "ㅣ", r_jong))
                        i += 2
                        continue

                    out.append(compose(l_cho, l_jung, "ㄹ"))
                    i += 1
                    continue

        out.append(tok[i])
        i += 1

    return "".join(out)


def rule_s_irregular(tok: str, pos_token: str = "") -> str:
    """
    ㅅ 불규칙 (sample-specific lexical rule):
    For listed stems, final ㅅ drops before vowel-initial endings.
    Important: only ㅅ drops; following vowels are kept as-is.

    Examples:
      낫아요 -> 나아요
      낫으면 -> 나으면
      짓어요 -> 지어요
      붓어요 -> 부어요
      젓어요 -> 저어요
      잇어요 -> 이어요
    """
    if not tok:
        return tok
    if pos_token and not _pos_is_predicate_like(pos_token):
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            right = tok[i + 1]
            l_cho, l_jung, l_jong = decompose(left)

            if l_cho and l_jong == "ㅅ" and _starts_with_vowel_syllable(right):
                prefix = tok[: i + 1]
                if any(prefix.endswith(stem) for stem in S_IRREGULAR_STEMS):
                    out.append(compose(l_cho, l_jung, " "))
                    i += 1
                    continue

        out.append(tok[i])
        i += 1

    return "".join(out)


def rule_b_irregular(tok: str) -> str:
    """
    ㅂ 불규칙 (sample-specific lexical rule):
    For listed stems, final ㅂ changes before vowel-initial endings.

    - Most stems: ㅂ -> 우-series
      춥어요 -> 추워요, 춥으면 -> 추우면
    - Special stems (돕/곱): ㅂ -> 오-series for 아/어
      돕어요 -> 도와요, 곱아요 -> 고와요
      (but still 우-series with 으-group: 도우면, 고우면)
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            right = tok[i + 1]
            l_cho, l_jung, l_jong = decompose(left)

            if l_cho and l_jong == "ㅂ":
                prefix = tok[: i + 1]
                if any(prefix.endswith(stem) for stem in B_REGULAR_EXCEPT_STEMS):
                    out.append(tok[i])
                    i += 1
                    continue
                is_u_stem = any(prefix.endswith(stem) for stem in B_IRREGULAR_U_STEMS)
                is_o_stem = any(prefix.endswith(stem) for stem in B_IRREGULAR_O_STEMS)
                if is_u_stem or is_o_stem:
                    left_no_jong = compose(l_cho, l_jung, " ")

                    # 돕/곱: 아/어 group uses 오-series (와/왔)
                    if is_o_stem and right in {"아", "어"}:
                        out.append(left_no_jong)
                        out.append("와")
                        i += 2
                        continue
                    if is_o_stem and right in {"았", "었"}:
                        out.append(left_no_jong)
                        out.append("왔")
                        i += 2
                        continue

                    # Default ㅂ irregular behavior (우-series)
                    if right in {"아", "어"}:
                        out.append(left_no_jong)
                        out.append("워")
                        i += 2
                        continue
                    if right in {"았", "었"}:
                        out.append(left_no_jong)
                        out.append("웠")
                        i += 2
                        continue
                    if right == "으":
                        out.append(left_no_jong)
                        out.append("우")
                        i += 2
                        continue
                    if right in {"ㅁ", "음"}:
                        out.append(left_no_jong)
                        out.append("움")
                        i += 2
                        continue
                    if right == "은":
                        out.append(left_no_jong)
                        out.append("운")
                        i += 2
                        continue
                    if right == "을":
                        out.append(left_no_jong)
                        out.append("울")
                        i += 2
                        continue

        out.append(tok[i])
        i += 1

    return "".join(out)


def rule_reo_irregular(tok: str, morph_parts=None, pos_token: str = "") -> str:
    """러 불규칙: 르-final stem + 어/었 -> 르러/르렀 (이르+어 -> 이르러).

    Unlike 르 불규칙 the stem keeps its 르 and the *ending* gains the ㄹ.
    Fires only for stems in REO_IRREGULAR_STEMS, which is empty by default and
    populated per reading by engine.realize_as.
    """
    if not tok or not REO_IRREGULAR_STEMS:
        return tok
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    active = {s for s in REO_IRREGULAR_STEMS if any(p.endswith(s) for p in parts)} if parts else set(REO_IRREGULAR_STEMS)
    if not active:
        return tok
    out = []
    i = 0
    while i < len(tok):
        ch = tok[i]
        if ch == "르" and i + 1 < len(tok) and any(tok[: i + 1].endswith(stem) for stem in active):
            r_cho, r_jung, r_jong = decompose(tok[i + 1])
            if r_cho == "ㅇ" and r_jung == "ㅓ":
                out.append(ch)
                out.append(compose("ㄹ", "ㅓ", r_jong))
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _active_reu_stems(morph_parts, pos_token: str):
    """르-irregular stems that a predicate-stem morpheme actually ends with.

    The rule scans the surface string, so it cannot tell the stem-final 르 of
    모르+아서 from the internal 르 of 무르익+는 (무르익다 is regular; 르 is not the
    stem end). Restricting to stems a morpheme really ends with keeps the rule
    off 무르익 while still firing on 모르, 부르 and the rest.
    """
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"] if pos_token else []
    pred = {"VV", "VA", "VX", "XSV", "XSA"}
    active = set()
    for i, p in enumerate(parts):
        if i < len(tags) and tags[i] not in pred:
            continue
        for stem in REU_IRREGULAR_STEMS:
            if p.endswith(stem):
                active.add(stem)
    return active


def rule_reu_irregular(tok: str, morph_parts=None, pos_token: str = "") -> str:
    """
    르 불규칙 (sample-specific lexical rule):
    For listed 르 stems:
    - 르 + 아/어/았/었 -> (previous syllable gets final ㄹ) + 라/러/랐/렀
    - 르 + 이(계열) -> (previous syllable gets final ㄹ) + 리(계열)

    Examples:
      다르어 -> 달라
      모르어서 -> 몰라서
      흐르어 -> 흘러
      빠르어 -> 빨라
      다르이 -> 달리
      구르이다 -> 굴리다

    With morphemes, only stems a predicate morpheme ends with are active, so the
    stem-internal 르 of 무르익 is left alone.
    """
    if not tok:
        return tok

    active_stems = _active_reu_stems(morph_parts, pos_token) if morph_parts else REU_IRREGULAR_STEMS

    out = []
    i = 0
    while i < len(tok):
        ch = tok[i]
        if ch == "르" and i > 0 and i + 1 < len(tok) and out:
            prefix = tok[: i + 1]
            if any(prefix.endswith(stem) for stem in REU_REGULAR_EXCEPT_STEMS):
                out.append(ch)
                i += 1
                continue
            if any(prefix.endswith(stem) for stem in active_stems):
                prev = out[-1]
                p_cho, p_jung, p_jong = decompose(prev)
                right = tok[i + 1]
                r_cho, r_jung, r_jong = decompose(right)

                # Need a plain syllable before 르 to receive the inserted ㄹ.
                if p_cho and p_jong == " ":
                    # Derivational -이 branch: ...르 + 이(계열) -> ...ㄹ + 리(계열)
                    if r_cho == "ㅇ" and r_jung == "ㅣ":
                        out[-1] = compose(p_cho, p_jung, "ㄹ")
                        out.append(compose("ㄹ", "ㅣ", r_jong))
                        i += 2
                        continue

                    # Annotation-noise branch after jaum merge:
                    # ...르 + (아/어 + ㄴ/ㄹ/ㅁ/ㅂ) -> ...른/를/름/릅
                    # e.g., 부르+어+ㄴ다 -> 부른다 (tokenized as 부르언다)
                    if r_cho == "ㅇ" and r_jung in {"ㅏ", "ㅓ"} and r_jong in {"ㄴ", "ㄹ", "ㅁ", "ㅂ"}:
                        out.append(compose("ㄹ", "ㅡ", r_jong))
                        i += 2
                        continue

                    # Endings 아/어/았/었 -> 라/러/랐/렀 with vowel harmony.
                    if right in {"아", "어", "았", "었"}:
                        use_ra = right in {"아", "았"} or (right in {"어", "었"} and p_jung in POSITIVE_VOWELS)
                        out[-1] = compose(p_cho, p_jung, "ㄹ")
                        if right in {"아", "어"}:
                            out.append("라" if use_ra else "러")
                        else:
                            out.append("랐" if use_ra else "렀")
                        i += 2
                        continue

        out.append(ch)
        i += 1

    return "".join(out)


def rule_u_irregular_pu(tok: str) -> str:
    """
    ㅜ 불규칙 (푸다 only):
    - 푸 + 어  -> 퍼
    - 푸 + 었 -> 펐

    Also normalizes base-contracted forms:
    - 풔 -> 퍼
    - 풨 -> 펐
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            right = tok[i + 1]
            l_cho, l_jung, l_jong = decompose(left)
            r_cho, r_jung, r_jong = decompose(right)

            # Direct sequence from morpheme join: 푸 + 어/었
            if l_cho == "ㅍ" and l_jung == "ㅜ" and l_jong == " " and r_cho == "ㅇ" and r_jung == "ㅓ":
                prefix = tok[: i + 1]
                if prefix.endswith("푸"):
                    if r_jong == "ㅆ":
                        out.append("펐")
                    else:
                        out.append("퍼")
                    i += 2
                    continue

        # The base merge may produce 풔/풨 from 푸어/푸었; normalize them back.
        c_cho, c_jung, c_jong = decompose(tok[i])
        if c_cho == "ㅍ" and c_jung == "ㅝ":
            if c_jong == " ":
                out.append("퍼")
                i += 1
                continue
            if c_jong == "ㅆ":
                out.append("펐")
                i += 1
                continue

        out.append(tok[i])
        i += 1

    return "".join(out)


def rule_eu_drop(tok: str) -> str:
    """
    ㅡ 탈락 (custom, generalized):
    If a syllable ending with vowel ㅡ is followed by 아/어/았/었,
    contract them into one syllable.
    Examples:
      바쁘았 -> 바빴
      나쁘았 -> 나빴
      예쁘었 -> 예뻤
      쓰었 -> 썼
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            right = tok[i + 1]

            l_cho, l_jung, l_jong = decompose(left)
            if l_cho and l_jung == "ㅡ" and l_jong == " ":
                if right in ("아", "어", "았", "었"):
                    new_jung = _choose_harmony_vowel(tok, i)
                    new_jong = "ㅆ" if right in ("았", "었") else " "
                    out.append(compose(l_cho, new_jung, new_jong))
                    i += 2
                    continue
        out.append(tok[i])
        i += 1

    return "".join(out)


def rule_eu_drop_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    ㅡ 탈락 with morpheme-boundary aware vowel harmony.

    In 안+쓰+어요, the harmony source must not cross from 쓰 back to the
    preceding adverb 안; 쓰 has no preceding stem syllable, so 쓰+어요 -> 써요.
    """
    if not tok or not pos_token or not morph_parts:
        return rule_eu_drop(tok)

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return rule_eu_drop(tok)

    predicate_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM"}
    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if tags[i] not in predicate_tags:
            continue
        # 어지(VX), the -어지다 auxiliary annotated as one token, is a ㅡ-drop
        # site just like a bare 어 ending: 끄+어지 -> 꺼지.
        is_ending = tags[i + 1] in ending_tags or (
            tags[i + 1] == "VX" and right and right[:1] in {"아", "어", "았", "었"}
        )
        if not is_ending:
            continue
        if not left or not right or not right.startswith(("아", "어", "았", "었")):
            continue
        if any(left.endswith(stem) for stem in REU_IRREGULAR_STEMS) and not any(
            left.endswith(stem) for stem in REU_REGULAR_EXCEPT_STEMS
        ):
            continue
        if any(left.endswith(stem) for stem in REO_IRREGULAR_STEMS):
            continue
        l_cho, l_jung, l_jong = decompose(left[-1])
        if not l_cho or l_jung != "ㅡ" or l_jong != " ":
            continue

        stem_prefix = left[:-1]
        new_jung = _choose_harmony_vowel(left, len(left) - 1)
        new_jong = "ㅆ" if right.startswith(("았", "었")) else " "
        contracted = stem_prefix + compose(l_cho, new_jung, new_jong) + right[1:]
        raw = _check_jaum_token(left + right)
        if raw != contracted and raw in tok:
            tok = tok.replace(raw, contracted, 1)

    return tok


def rule_drop_aeo_before_nika_myeon(tok: str) -> str:
    """
    Annotation-noise cleanup for patterns like:
      예쁘+어+니까 -> 예쁘니까
      나쁘+아+면   -> 나쁘면
      크+어+고     -> 크고

    This is intentionally narrower than ㅡ 규칙 활용:
    we delete the inserted 아/어 only when followed by
    니(까...), 면, or 고.
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 2 < len(tok):
            left = tok[i]
            mid = tok[i + 1]
            right = tok[i + 2]

            l_cho, l_jung, l_jong = decompose(left)
            r_cho, r_jung, _ = decompose(right)
            if (
                l_cho
                and l_jung == "ㅡ"
                and l_jong == " "
                and mid in {"아", "어"}
                and (
                    (r_cho == "ㄴ" and r_jung == "ㅣ")
                    or (r_cho == "ㅁ" and r_jung == "ㅕ")
                    or (r_cho == "ㄱ" and r_jung == "ㅗ")
                )
            ):
                out.append(left)
                i += 2
                continue

        out.append(tok[i])
        i += 1

    return "".join(out)


def rule_drop_ao_before_formal_ending_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Annotation-noise cleanup for formal endings:
      ...어/아 + ㅂ니다/습니다 -> ...ㅂ니다/습니다

    Examples:
      오+아+ㅂ니다     -> 옵니다
      싶+어+습니다     -> 싶습니다
      싶+었+어+습니다  -> 싶었습니다
      보+았+어+습니다  -> 봤습니다

    Apply only with explicit morpheme/POS boundary evidence.
    """
    if not tok or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"] if pos_token else []
    if len(parts) < 2:
        return tok

    prev_allowed_tags = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN", "EP", "EC", "ETN", "ETM", "NA"}

    for i in range(1, len(parts) - 1):
        mid = parts[i]
        right = parts[i + 1]
        if mid not in {"어", "아"}:
            continue

        right_tag = tags[i + 1] if i + 1 < len(tags) else ""
        if right_tag != "EF":
            continue
        if not (right.startswith("습니다") or right.startswith("ㅂ니다")):
            continue

        prev = parts[i - 1]
        prev_tag = tags[i - 1] if i - 1 < len(tags) else ""
        if prev_tag and prev_tag not in prev_allowed_tags:
            continue

        raw = _check_jaum_token(prev + mid + right)
        good = _check_jaum_token(prev + right)
        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)
            continue

        # Fallback when the local context is represented as the suffix chunk.
        raw2 = _check_jaum_token(mid + right)
        good2 = _check_jaum_token(right)
        if raw2 != good2 and raw2 in tok:
            tok = tok.replace(raw2, good2, 1)

    return tok


def rule_ss_yo_to_eoyo(tok: str) -> str:
    """
    Normalize ...ㅆ요 -> ...ㅆ어요 for polite past forms.
    Examples:
      예뻤요 -> 예뻤어요
      썼요 -> 썼어요
    """
    if not tok:
        return tok

    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok) and tok[i + 1] == "요":
            cho, jung, jong = decompose(tok[i])
            if cho and jong == "ㅆ":
                out.append(tok[i])
                out.append("어요")
                i += 2
                continue
        out.append(tok[i])
        i += 1
    return "".join(out)


def rule_si_eoyo_to_seyo(tok: str) -> str:
    """
    Normalize honorific polite long form:
      ...시어요 -> ...세요

    Examples:
      안녕하시어요 -> 안녕하세요
      먹으시어요 -> 먹으세요
    """
    if not tok:
        return tok
    return tok.replace("시어요", "세요")


def rule_si_eoyo_to_seyo_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Apply ...시+어요 -> ...세요 only when '시' is EP (honorific prefinal ending).

    This avoids false positives where '시' is part of a lexical stem:
      마시+어요 (VV+EF) -> do not apply
      하+시+어요 (VV+EP+EF) -> apply
      계시+어요 (VV+EF) -> apply (lexical honorific stem)
      주무시+어요 (VV+EF) -> apply (lexical honorific stem)

    """
    if not tok or "시어요" not in tok:
        return tok
    if not pos_token:
        return tok

    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    lexical_honorific_si = {"계시", "주무시"}
    if "EP" not in tags:
        # Lexical honorific verb stems should still contract:
        # 계시+어요 -> 계세요, 주무시+어요 -> 주무세요
        if parts:
            n = min(len(parts), len(tags))
            for i in range(n - 1):
                if tags[i] not in {"VV", "VA", "VX"}:
                    continue
                if not any(parts[i].endswith(stem) for stem in lexical_honorific_si):
                    continue
                right = parts[i + 1]
                if right.startswith("어") or (i + 2 < n and right == "어" and parts[i + 2].startswith("요")):
                    return tok.replace("시어요", "세요")
        return tok

    if parts:
        n = min(len(parts), len(tags))
        for i in range(n - 1):
            if not parts[i].endswith("시") or tags[i] != "EP":
                continue
            right = parts[i + 1]
            if right.startswith("어"):
                return tok.replace("시어요", "세요")
            if i + 2 < n and right == "어" and parts[i + 2].startswith("요"):
                return tok.replace("시어요", "세요")
        return tok

    # Fallback when morpheme parts are unavailable:
    # only allow if EP exists in this eojeol.
    return tok.replace("시어요", "세요")


def rule_ha_eo_contraction(tok: str) -> str:
    """
    Normalize 하+어 contraction:
      하어 -> 해
      하었 -> 했

    Examples:
      삭제하어야 -> 삭제해야
      공부하어서 -> 공부해서
      생각하었어요 -> 생각했어요
    """
    if not tok:
        return tok
    # Intermediate merge artifacts from 하+어(었) sequences.
    # NOTE:
    # - Keep this fallback conservative because it has no morpheme/POS context.
    # - Do NOT use broad "하도 -> 해도" here; it breaks forms like "다하도록".
    tok = tok.replace("하야", "해야")
    tok = tok.replace("하서", "해서")
    tok = tok.replace("하요", "해요")
    tok = tok.replace("하어", "해")
    tok = tok.replace("하았", "했")
    tok = tok.replace("하었", "했")
    tok = tok.replace("핬", "했")
    return tok


def _merge_ha_with_eo_ending(ending: str) -> str:
    """
    Merge 하 + (아/어/았/었...) -> 해/했...
    """
    if not ending:
        return ending
    if ending.startswith(("었", "았")):
        return "했" + ending[1:]
    if ending.startswith(("어", "아")):
        return "해" + ending[1:]
    return "하" + ending


def _merge_ha_with_eul_ending(ending: str) -> str:
    """
    Merge 하 + (을/ㄹ...) ending into 할...

    Examples:
      하 + 을      -> 할
      하 + 을수록  -> 할수록
      하 + 을까    -> 할까
      하 + ㄹ까    -> 할까
    """
    if not ending:
        return ending
    if ending.startswith("을"):
        return "ㄹ" + ending[1:]
    if ending.startswith("ㄹ"):
        return ending
    return "을" + ending


def rule_ha_eul_to_hal_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Morpheme/POS-aware normalization for 하 + 을/ㄹ ending:
      ...하 + 을(ETM/EC/EF) -> ...할...

    Apply only in predicate + ending boundaries to avoid noun-particle cases
    such as JKO("을").
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EC", "EF", "ETM"}

    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if not left or not right:
            continue
        if tags[i] not in pred_tags or tags[i + 1] not in ending_tags:
            continue
        if not left.endswith("하"):
            continue
        if not right.startswith(("을", "ㄹ")):
            continue

        bad = _check_jaum_token(left + right)
        good = _check_jaum_token(left + _merge_ha_with_eul_ending(right))
        if bad != good and bad in tok:
            tok = tok.replace(bad, good, 1)

    return tok


def rule_ha_eo_contraction_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Morpheme/POS-aware 하다 축약.
    Apply only when a predicate '...하' morpheme is followed by vowel-initial
    ending (아/어/았/었...). This prevents over-application on unrelated forms
    like "다+하+도록".
    """
    if not tok or not pos_token:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if not left or not right:
            continue
        if tags[i] not in pred_tags:
            continue
        if not left.endswith("하"):
            continue
        if not right.startswith(("어", "아", "었", "았")):
            continue

        raw = _check_jaum_token(left + right)
        good = left[:-1] + _merge_ha_with_eo_ending(right)
        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    # Also keep conservative fallback artifacts if still present.
    tok = rule_ha_eo_contraction(tok)
    return tok


def rule_ae_irregular_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Handle high-frequency 애 불규칙 축약 at morpheme boundary:
      그러+어... -> 그래...
      이러+어... -> 이래...
      저러+어... -> 저래...
      어쩌+어... -> 어째...
      그러+하+게 -> 그렇게...
      이러+하+게 -> 이렇게...
      저러+하+게 -> 저렇게...
      어떠+하+게 -> 어떻게...
    """
    if not tok or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"] if pos_token else []
    if len(parts) < 2:
        return tok

    eo_stem_map = {
        "그러": "그래",
        "이러": "이래",
        "저러": "저래",
        "어쩌": "어째",
        "어떠": "어때",
    }
    ha_ge_stem_map = {
        "그러": "그렇",
        "이러": "이렇",
        "저러": "저렇",
        "어떠": "어떻",
    }

    for i in range(len(parts) - 1):
        left = parts[i]
        right = parts[i + 1]
        if not left or not right:
            continue

        matched = ""
        repl = ""
        for stem, rep in eo_stem_map.items():
            if left.endswith(stem):
                matched = stem
                repl = rep
                break
        if matched and right.startswith(("어", "었")):
            new_left = left[: -len(matched)] + repl
            r_cho, _, r_jong = decompose(right[0])
            if r_cho == "ㅇ":
                l_cho, l_jung, _ = decompose(new_left[-1])
                if l_cho:
                    merged = compose(l_cho, l_jung, r_jong)
                    good = new_left[:-1] + merged + right[1:]

                    raw = _check_jaum_token(left + right)
                    pre = _merge_vowel_pair(left, right)
                    for cand in (pre, raw):
                        if cand != good and cand in tok:
                            tok = tok.replace(cand, good, 1)
                            break

        # ...러/떠 + 하 + 게 -> ...렇/떻 + 게
        if i + 2 >= len(parts):
            continue
        third = parts[i + 2]
        if right != "하" or not third.startswith("게"):
            continue
        matched = ""
        repl = ""
        for stem, rep in ha_ge_stem_map.items():
            if left.endswith(stem):
                matched = stem
                repl = rep
                break
        if not matched:
            continue
        if tags:
            # left can be XR (그러/이러/저러/어떠), middle should be predicate suffix.
            if i + 1 >= len(tags) or tags[i + 1] not in {"XSA", "XSV", "VV", "VA"}:
                continue
            if i + 2 >= len(tags) or tags[i + 2] not in {"EC", "EF", "ETN", "ETM", "EP"}:
                continue

        good = left[: -len(matched)] + repl
        raw = _check_jaum_token(left + right)
        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_ha_aya_aux_collapse(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Collapse obligation sequence inside one eojeol:
      하+아야+하+... -> 해야...
      하+어야+하+... -> 해야...
      하+여야+하+... -> 해야...
    Example:
      하아야하겠습니다 -> 해야겠습니다
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    for i in range(n - 2):
        left = parts[i]
        mid = parts[i + 1]
        right = parts[i + 2]
        if not left.endswith("하"):
            continue
        if not mid.startswith(("아야", "어야", "여야")):
            continue
        if tags[i] not in pred_tags:
            continue
        if tags[i + 1] not in {"EC", "EF"}:
            continue
        if tags[i + 2] not in pred_tags:
            continue
        if not right.endswith("하"):
            continue

        raw = _check_jaum_token(left + mid + right)
        good = _check_jaum_token(left[:-1] + "해" + mid[1:])
        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_ha_omission_after_aya_before_get(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Auxiliary omission (하- 생략) in intention pattern:
      X+아야/어야+하+겠... -> X+아야/어야+겠...

    Examples:
      만나아야하겠어요 -> 만나아야겠어요
      가아야하겠어요 -> 가아야겠어요
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 4:
        return tok

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    for i in range(n - 3):
        left = parts[i]
        mid = parts[i + 1]
        aux = parts[i + 2]
        nxt = parts[i + 3]
        if not left or not mid or not aux or not nxt:
            continue
        if tags[i] not in pred_tags:
            continue
        if tags[i + 1] not in {"EC", "EF"} or not mid.startswith(("아야", "어야")):
            continue
        if aux != "하" or tags[i + 2] not in pred_tags:
            continue
        if tags[i + 3] != "EP" or not nxt.startswith("겠"):
            continue

        raw = _check_jaum_token(left + mid + aux + nxt)
        # 가+아야+하+겠 -> 가야겠: merge the same-vowel pair locally, then drop 하.
        # The boundary merge has usually already fused left+mid in the token
        # (가야하겠), so that form is the first candidate.
        pre = _check_jaum_token(_merge_vowel_pair(left, mid) + aux + nxt)
        good = _check_jaum_token(_merge_vowel_pair(left, mid) + nxt)
        for cand in (pre, raw):
            if cand != good and cand in tok:
                tok = tok.replace(cand, good, 1)
                break

    return tok


def rule_preserve_lexical_hayeo(tok: str, morph_parts=None) -> str:
    """
    Preserve lexicalized formal form for a small stable set:
      비롯하+아 -> 비롯하여
    """
    if not tok or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    for i in range(len(parts) - 1):
        left = parts[i]
        right = parts[i + 1]

        good = ""
        # Fused boundary: 비롯하 + 아
        if left.endswith("비롯하") and right == "아":
            good = left + "여"
        # Split boundary: 비롯 + 하 + 아
        elif i + 2 < len(parts) and left == "비롯" and parts[i + 1] == "하" and parts[i + 2] == "아":
            good = left + "하여"
        if not good:
            continue

        # The boundary merge writes 하+여 as 해; put the lexical 하여 back.
        bad = good.replace("하였", "했", 1) if "하였" in good else good.replace("하여", "해", 1)
        if bad != good and bad in tok:
            tok = tok.replace(bad, good, 1)
    return tok


def rule_semivowel_contraction(tok: str) -> str:
    """
    Semi-vowel contractions (반모음화/축약):
      리어 -> 려, 지어 -> 져, 치어 -> 쳐, 보이어 -> 보여
      ㅗ+아 -> ㅘ, 되어요/되어요 -> 돼요

    This is intentionally constrained:
    - explicit lexical patterns (지어/치어/리어/이어, 되어요)
    - plus generic ㅣ+어서/어야/었 contraction
    - plus generic ㅜ+어(야/요/서)/었 contraction
    so broad ㅣ+어요 cases (e.g., 피어요) stay unchanged.
    """
    if not tok:
        return tok

    # 되+어 polite contraction (limited): 되어요/되어요 -> 돼요
    tok = tok.replace("되어요", "돼요")

    # Generic: stem-final ㅣ + 어서/었 -> ㅕ서/ㅕㅆ
    # Examples: 다니어서 -> 다녀서, 붐비어서 -> 붐벼서
    out = []
    i = 0
    while i < len(tok):
        if i + 1 < len(tok):
            left = tok[i]
            right = tok[i + 1]
            l_cho, l_jung, l_jong = decompose(left)
            r_cho, r_jung, r_jong = decompose(right)
            if l_cho and l_jong == " " and r_cho == "ㅇ":
                next_ch = tok[i + 2] if i + 2 < len(tok) else ""
                # ...ㅣ + 었...
                if l_jung == "ㅣ" and r_jung == "ㅓ" and r_jong == "ㅆ":
                    out.append(compose(l_cho, "ㅕ", r_jong))
                    i += 2
                    continue
                # ...ㅣ + 어 + 서...
                if l_jung == "ㅣ" and r_jung == "ㅓ" and next_ch == "서":
                    out.append(compose(l_cho, "ㅕ", r_jong))
                    i += 2
                    continue
                # ...ㅣ + 어 + 요... (prefer contraction for multi-syllable stems)
                # Example: 다니어요 -> 다녀요, 붐비어요 -> 붐벼요
                # Keep single-syllable forms like 피어요 unchanged.
                if l_jung == "ㅣ" and r_jung == "ㅓ" and next_ch == "요" and i > 0:
                    out.append(compose(l_cho, "ㅕ", r_jong))
                    i += 2
                    continue
                # ...ㅣ + 어 + 야... (prefer contraction for multi-syllable stems)
                # Example: 지키어야 -> 지켜야
                # Keep single-syllable forms like 피어야 unchanged.
                if l_jung == "ㅣ" and r_jung == "ㅓ" and next_ch == "야" and i > 0:
                    out.append(compose(l_cho, "ㅕ", r_jong))
                    i += 2
                    continue
                # ...ㅜ + 어(야/요/서/도)/었...
                # Examples: 주어야 -> 줘야, 주어서 -> 줘서, 주어도 -> 줘도, 주었 -> 줬
                if l_jung == "ㅜ" and r_jung == "ㅓ" and r_jong == "ㅆ":
                    out.append(compose(l_cho, "ㅝ", r_jong))
                    i += 2
                    continue
                if l_jung == "ㅜ" and r_jung == "ㅓ" and next_ch in {"야", "요", "서", "도"}:
                    out.append(compose(l_cho, "ㅝ", r_jong))
                    i += 2
                    continue
                # ...ㅗ + 아/았...
                # Examples: 보아요 -> 봐요, 오아요 -> 와요, 보았 -> 봤
                if l_jung == "ㅗ" and r_jung == "ㅏ" and r_jong == "ㅆ":
                    out.append(compose(l_cho, "ㅘ", r_jong))
                    i += 2
                    continue
                if l_jung == "ㅗ" and r_jung == "ㅏ":
                    out.append(compose(l_cho, "ㅘ", r_jong))
                    i += 2
                    continue
        out.append(tok[i])
        i += 1
    return "".join(out)


def rule_semivowel_contraction_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Morpheme-aware 반모음화.
    Apply only across morpheme boundaries so in-morpheme strings like "이어지"
    are not altered.
    """
    if not tok or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"] if pos_token else []
    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    if len(parts) < 2:
        return tok

    for i in range(len(parts) - 1):
        left = parts[i]
        right = parts[i + 1]
        nxt = parts[i + 2] if i + 2 < len(parts) else ""
        if not left or not right:
            continue

        l_cho, l_jung, l_jong = decompose(left[-1])
        r_cho, r_jung, r_jong = decompose(right[0])
        if not l_cho or l_jong != " " or r_cho != "ㅇ":
            continue

        # 반모음화 is a stem->ending contraction, so the boundary must be a real
        # conjugation site: a predicate stem (or honorific 시/EP) meeting an
        # ending. Without this a vowel-final noun or adverb merges into the next
        # vowel-initial morpheme — 바로+앞 -> 뢒, 터무니+없 -> 녒, 말도+안 -> 돤.
        if not (
            i < len(tags)
            and tags[i] in (pred_tags | {"EP"})
            and i + 1 < len(tags)
            and tags[i + 1] in {"EC", "EF", "EP", "ETN", "ETM", "NA"}
        ):
            continue
        # A registered compound keeps its linking vowel apart: 피어나다, never
        # 펴나다, though 피+어요 alone contracts to 펴요.
        if _is_preserved_compound(parts, tags, i):
            continue

        new_jung = ""
        good_right = right
        good_r_jong = r_jong
        # ㅣ + 어/었(/annotation-noise 아/았) -> ㅕ...
        # Default: multi-syllable stems (e.g., 다니+어서 -> 다녀서)
        # Extra allow:
        # - predicate stems at explicit morpheme boundaries (e.g., 피+어요 -> 펴요)
        # - honorific EP '시' before 어/었-series (하시어요 -> 하세요, 하시었다 -> 하셨다)
        if l_jung == "ㅣ" and r_jung in {"ㅓ", "ㅏ"}:
            # Preserve the lexical form "아니었..." (e.g., 아니었다) as-is.
            # We still treat it as a semivowel candidate in labeling, but do not
            # force contraction to 아녔... in reconstruction.
            if left == "아니" and right.startswith("었"):
                continue
            allow_i_eo = len(left) >= 2
            if not allow_i_eo and i < len(tags) and tags[i] in {"VV", "VA", "VX"}:
                if right.startswith(("어요", "어야", "어서", "었", "아요", "아야", "아서", "았")):
                    allow_i_eo = True
                elif right in {"어", "아"}:
                    if nxt.startswith(("요", "야", "서")):
                        allow_i_eo = True
                    elif i + 1 < len(tags) and tags[i + 1] in {"EC", "EF", "ETN", "ETM", "NA"}:
                        allow_i_eo = True
            if not allow_i_eo and i < len(tags) and tags[i] == "EP" and left == "시":
                allow_i_eo = True
            if allow_i_eo:
                new_jung = "ㅕ"
            else:
                continue
        # ㅗ + 아/았 -> ㅘ...
        elif l_jung == "ㅗ" and r_jung == "ㅏ":
            new_jung = "ㅘ"
        # 되 + 어/었 -> 돼/됐 (e.g., 되+어요 -> 돼요, 되+었+다 -> 됐다)
        elif left.endswith("되") and r_jung == "ㅓ":
            if right.startswith(("어", "었")):
                new_jung = "ㅙ"
            else:
                continue
        # ㅜ + 어(야/요/서/도)/었 -> ㅝ...
        # Plus annotation-noise normalization:
        #   우-ending predicate + 아/았 -> (어/었) -> ㅝ...
        elif l_jung == "ㅜ":
            right_u = right
            if r_jung == "ㅏ":
                ending_tags = {"EC", "EF", "EP", "ETN", "ETM", "NA"}
                # Only normalize in explicit predicate boundary.
                if not (
                    left.endswith("우")
                    and i < len(tags)
                    and tags[i] in pred_tags
                    and i + 1 < len(tags)
                    and tags[i + 1] in ending_tags
                ):
                    continue
                if right.startswith("았"):
                    right_u = "었" + right[1:]
                elif right.startswith("아"):
                    right_u = "어" + right[1:]
                else:
                    continue
            elif r_jung != "ㅓ":
                continue

            if right_u.startswith(("었", "어요", "어야", "어서", "어도")):
                new_jung = "ㅝ"
            elif right_u == "어" and nxt.startswith(("야", "요", "서", "도")):
                new_jung = "ㅝ"
            elif right_u == "어" and i + 1 < len(tags) and tags[i + 1] in {"EC", "EF", "ETN", "ETM", "NA"}:
                # e.g., 배우+어 -> 배워
                new_jung = "ㅝ"
            elif right_u == "어" and i + 2 < len(tags) and tags[i + 2] in pred_tags:
                # e.g., 배우+어+보(+시+어요) -> 배워보(세요)
                new_jung = "ㅝ"
            else:
                continue

            # Use normalized right side only for output construction.
            good_right = right_u
            _, _, good_r_jong = decompose(good_right[0])
        else:
            continue

        good = left[:-1] + compose(l_cho, new_jung, good_r_jong) + good_right[1:]
        raw = _check_jaum_token(left + right)
        if raw != good and raw in tok:
            # Fallback for cases where the current token still has raw boundary
            # text (e.g., 하시었다) even if the local merge for the raw pair equals good.
            tok = tok.replace(raw, good, 1)

    return tok


def rule_ieyo_after_vowel(tok: str) -> str:
    """
    Copula polite contraction with context:
      ...V + 이에요 -> ...V + 예요

    Keep consonant-ending cases unchanged:
      사람이에요 (keep), 학생이에요 (keep)
      거이에요 -> 거예요
    """
    if not tok:
        return tok

    out = []
    i = 0
    pat = "이에요"
    while i < len(tok):
        if tok.startswith(pat, i) and out:
            p_cho, _, p_jong = decompose(out[-1])
            if p_cho and p_jong == " ":
                out.extend(list("예요"))
                i += len(pat)
                continue
        out.append(tok[i])
        i += 1
    return "".join(out)


def rule_np_eui_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Pronoun + genitive short forms:
      나+의 -> 내
      저+의 -> 제

    Apply only with explicit morpheme/POS evidence:
      NP + JKG
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    short_map = {"나": "내", "저": "제"}
    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if left not in short_map or right != "의":
            continue
        if tags[i] != "NP" or tags[i + 1] != "JKG":
            continue

        raw = _check_jaum_token(left + right)
        good = short_map[left]
        if raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_nugu_ga_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Pronoun contraction:
      누구+가 (NP+JKS/JKC) -> 누가
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if left != "누구" or right != "가":
            continue
        if tags[i] != "NP" or tags[i + 1] not in {"JKS", "JKC"}:
            continue

        raw = _check_jaum_token(left + right)
        if raw in tok:
            tok = tok.replace(raw, "누가", 1)
            continue

    return tok


def rule_na_ga_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Pronoun contraction:
      나+가 (NP+JKS) -> 내가
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if left != "나" or right != "가":
            continue
        if tags[i] != "NP" or tags[i + 1] != "JKS":
            continue

        raw = _check_jaum_token(left + right)
        if raw in tok:
            tok = tok.replace(raw, "내가", 1)
            continue

    return tok


def rule_mwo_inga_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Pronoun contraction (narrow case):
      뭐+이+ㄴ가 (NP+VCP/VCN+E*) -> 뭔가
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        if n >= 2 and parts[0] == "이" and tags[0] in {"VCP", "VCN"} and parts[1].startswith(("라는", "란", "라")):
            raw = _check_jaum_token(parts[0] + parts[1])
            good = _check_jaum_token(parts[1])
            if raw != good and raw in tok:
                return tok.replace(raw, good, 1)
        return tok

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    for i in range(n - 2):
        left = parts[i]
        mid = parts[i + 1]
        right = parts[i + 2]
        if left != "뭐" or mid != "이" or not right.startswith("ㄴ가"):
            continue
        if tags[i] != "NP" or tags[i + 1] not in {"VCP", "VCN"} or tags[i + 2] not in ending_tags:
            continue

        raw = _check_jaum_token(left + mid + right)
        good = _check_jaum_token(left + right)
        if raw in tok:
            tok = tok.replace(raw, good, 1)
            continue

    return tok


def rule_nugu_inga_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Pronoun contraction (narrow case):
      누구+이+ㄴ가 (NP+VCP/VCN+E*) -> 누군가

    Works with trailing particles too:
      누구+이+ㄴ가+가 -> 누군가가
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    for i in range(n - 2):
        left = parts[i]
        mid = parts[i + 1]
        right = parts[i + 2]
        if left != "누구" or mid != "이" or not right.startswith("ㄴ가"):
            continue
        if tags[i] != "NP" or tags[i + 1] not in {"VCP", "VCN"} or tags[i + 2] not in ending_tags:
            continue

        raw = _check_jaum_token(left + mid + right)
        good = _check_jaum_token(left + right)
        if raw in tok:
            tok = tok.replace(raw, good, 1)
            continue

    return tok


def rule_mueot_r_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Pronoun contraction:
      무엇+ㄹ / 무엇+을 (NP+JKO) -> 뭘
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if left != "무엇" or right not in {"ㄹ", "을"}:
            continue
        if tags[i] != "NP" or tags[i + 1] != "JKO":
            continue

        raw = _check_jaum_token(left + right)
        if raw in tok:
            tok = tok.replace(raw, "뭘", 1)
            continue

    return tok


def rule_geot_i_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Bound noun contraction:
      것+이 (NNB+JKS/JKC) -> 게
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 2:
        return tok

    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        # 거+이 always contracts: the corpus writes 게 in every row (6:0) and
        # bare 거이 is not a form.
        if left not in {"것", "거"} or right != "이":
            continue
        if tags[i] != "NNB" or tags[i + 1] not in {"JKS", "JKC"}:
            continue
        # 것이 and a following predicate stem belong to different eojeols; they
        # only share one here because the source text has no space. Contracting
        # to 게 then lets the base merge delete the stem's own vowel
        # (그런+것+이+아니+ㄴ -> 그런게아닌 -> 그런게닌), so leave 것이 alone.
        if i + 2 < n and tags[i + 2] in {"VV", "VA", "VX", "VCP", "VCN"}:
            continue

        raw = _check_jaum_token(left + right)
        if raw in tok:
            tok = tok.replace(raw, "게", 1)
            continue

    return tok


def rule_de_e_da_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """The '-ㄴ데다(가)' construction: 데(NNB) + 에(JKB) -> 데다.

    Every corpus realization drops the 에 (시간인데다, 가시화되는데다), matching
    the standard spelling of the construction; 데에다 is not a form. The 다(가)
    may be a separate JX morpheme (데+에+다) or fused onto the particle
    (데+에다), so gate on 데+에(JKB) alone.
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if not (parts[i] == "데" and tags[i] == "NNB" and tags[i + 1] == "JKB"):
            continue
        # The construction ends in 다(가): 에다 fused (데+에다), or 에 with a
        # following 다(JX) (데+에+다). 데+에+도 (둘러보는데에도) keeps the 에.
        is_da = parts[i + 1].startswith("에다") or (
            parts[i + 1] == "에" and i + 2 < n and parts[i + 2].startswith("다") and tags[i + 2] == "JX"
        )
        if is_da and "데에" in tok:
            tok = tok.replace("데에", "데", 1)
    return tok


def rule_copula_i_haplology(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """Copula 이(VCP) before an 이-initial ending collapses the doubled 이.

    신문+이+이든 -> 신문이든 (not 신문이이든). The collapse is of two identical
    이 syllables, so it applies after a consonant host too; 신문이든 is the only
    corpus realization.
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] == "이" and tags[i] == "VCP" and parts[i + 1].startswith("이") \
                and tags[i + 1] in {"EC", "EF", "ETM", "ETN"}:
            if "이이" in tok:
                tok = tok.replace("이이", "이", 1)
    return tok


def rule_copula_drop_before_yamallo(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """After a vowel-final host the copula drops before 야말로(JX): 어머니야말로.

    이야말로 is the particle; after a vowel-final noun its 이 (annotated VCP)
    drops (어머니야말로), the same ㅣ 탈락 as before an ending. After a consonant
    it stays (책이야말로), so gate on a vowel-final host.
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if not (parts[i + 1].startswith("야말로") and tags[i + 1] == "JX"):
            continue
        if i == 0 or parts[i] != "이" or tags[i] != "VCP":
            continue
        host = parts[i - 1]
        if not host or not ("가" <= host[-1] <= "힣"):
            continue
        cho, _jung, jong = decompose(host[-1])
        if cho and jong == " " and "이야말로" in tok:
            tok = tok.replace("이야말로", "야말로", 1)
    return tok


def rule_b_stem_u_annotated(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """A ㅂ-irregular conjugation with the 우 folded into the annotated ending.

    When the annotator writes the irregular 우 into the ending itself — as its
    own morpheme (아쉽+우+ㄹ) or fused with a coda (아쉽+운, 춥+울, 즐겁+움) — the
    stem's ㅂ has already yielded, so the concatenation must drop it: 아쉽운 ->
    아쉬운, 춥울 -> 추울, 즐겁움 -> 즐거움. Gated on the ending starting with a
    ㅇ+ㅜ syllable, which only happens for a pre-resolved ㅂ-irregular, so
    regular ㅂ stems are untouched.
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        stem = parts[i]
        end = parts[i + 1]
        if not stem or not end or tags[i] not in {"VV", "VA", "VX", "XSV", "XSA"}:
            continue
        if tags[i + 1] not in {"EC", "EP", "ETM", "ETN"}:
            continue
        e_cho, e_jung, _ = decompose(end[0])
        if e_cho != "ㅇ" or e_jung != "ㅜ":
            continue
        cho, jung, jong = decompose(stem[-1])
        if not cho or jong != "ㅂ":
            continue
        # In the token the stem's last syllable is intact (ㅂ coda) followed by
        # the 우-initial ending syllable; drop the ㅂ.
        bad = stem[-1] + end[0]
        good = compose(cho, jung, " ") + end[0]
        if bad in tok:
            tok = tok.replace(bad, good, 1)
    return tok


def rule_ideunji_after_vowel(tok: str) -> str:
    """
    Copula contraction with context:
      ...V + 이든지 -> ...V + 든지

    Keep consonant-ending cases unchanged:
      학생이든지 (keep)
      언제이든지 -> 언제든지
    """
    if not tok:
        return tok

    out = []
    i = 0
    pat = "이든지"
    while i < len(tok):
        if tok.startswith(pat, i) and out:
            p_cho, _, p_jong = decompose(out[-1])
            if p_cho and p_jong == " ":
                out.extend(list("든지"))
                i += len(pat)
                continue
        out.append(tok[i])
        i += 1
    return "".join(out)


def rule_irago_after_vowel(tok: str) -> str:
    """
    Copula contraction with context:
      ...V + 이라고 -> ...V + 라고

    Keep consonant-ending cases unchanged:
      학생이라고 (keep)
      결과이라고 -> 결과라고
    """
    if not tok:
        return tok

    out = []
    i = 0
    pat = "이라고"
    while i < len(tok):
        if tok.startswith(pat, i) and out:
            p_cho, _, p_jong = decompose(out[-1])
            if p_cho and p_jong == " ":
                out.extend(list("라고"))
                i += len(pat)
                continue
        out.append(tok[i])
        i += 1
    return "".join(out)


def rule_geo_ida_to_geoda_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Contraction for NNB '거' + copula:
      거+이+다 -> 거다
      거+이+죠 -> 거죠

    Keep this lexicalized to avoid over-applying generic N+이다 contractions.
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    for i in range(n - 2):
        if parts[i] != "거":
            continue
        if tags[i] != "NNB":
            continue
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] != "EF" or not parts[i + 2].startswith(("다", "죠")):
            continue

        bad = _check_jaum_token(parts[i] + parts[i + 1] + parts[i + 2])
        good = _check_jaum_token(parts[i] + parts[i + 2])
        if bad != good and bad in tok:
            tok = tok.replace(bad, good, 1)
    return tok


def rule_geot_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Bound noun '것' short forms in copula constructions:
      것+이+ㅂ니다 -> 겁니다
      것+이+라고 -> 거라고
      것+이+다 -> 거다

    Apply only with explicit morpheme/POS evidence:
      것(NNB) + 이(VCP/VCN) + E*
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    right_prefixes = (
        "ㅂ",
        "다",
        "ㄴ다",
        "라고",
        "구요",
        "군요",
        "라도",
        "라면",
        "라서",
        "라는",
        "란",
        "라",
        "야",
        "지",
        "지만",
        "면",
        "니",
        "며",
        "고",
        "ㄴ가",
        "는가",
        "ㄹ까",
        "ㄴ데",
        "는데",
        "니까",
        "에요",
    )
    follow_i_drop_prefixes = ("라고", "라도", "라면", "라서", "라는", "란", "라")

    # 것+이 keeps the copula before these endings (것이다 353:9, 것이라고 63:28,
    # 것이라는 26:2, 것인가 8:5, 것인지 10:8, 것이란 5:1, 것이며 4:0). The
    # contraction (거다, 거라고) is the corpus minority there. Keyed on the
    # ending, so the choice does not depend on which corpus the eojeol is from.
    geot_keep = ("다", "라고", "라는", "란", "며", "지만", "ㄴ가", "는가", "ㄴ지", "는지", "니까", "었")
    for i in range(n - 2):
        left = parts[i]
        cop = parts[i + 1]
        right = parts[i + 2]
        if left != "것" or tags[i] != "NNB":
            continue
        if cop != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] not in ending_tags:
            continue
        # ㄴ가요 (higher-register question) contracts (건가요 4:0) even though
        # ㄴ가 keeps the copula (것인가 8:1); the 요 flips it.
        if right.startswith(geot_keep) and not right.startswith(("ㄴ가요", "는가요")):
            continue
        if not right.startswith(right_prefixes):
            continue

        raw = _check_jaum_token(left + cop + right)
        if right.startswith("에요"):
            good = _check_jaum_token("거예요" + right[2:])
        else:
            good = _check_jaum_token("거" + right)

        # Preserve following case particle after ...것인가+에.
        # Without this span-level handling, 것이ㄴ가에 can be shortened as 건가,
        # dropping the post-ending 에.
        if i + 3 < n and right.startswith(("ㄴ가", "는가")):
            nxt = parts[i + 3]
            nxt_tag = tags[i + 3]
            if nxt and nxt_tag == "JKB" and nxt.startswith("에"):
                raw4 = _check_jaum_token(left + cop + right + nxt)
                good4 = _check_jaum_token("거" + right + nxt)
                if raw4 != good4 and raw4 in tok:
                    tok = tok.replace(raw4, good4, 1)
                elif good in tok and good4 not in tok:
                    tok = tok.replace(good, good4, 1)
                continue

        # Handle chained copula after 것 준말:
        #   것+이+ㄹ까+이+라* -> 걸까+라*
        # (e.g., 것일까이라는 -> 걸까라는)
        if i + 4 < n:
            mid2 = parts[i + 3]
            right2 = parts[i + 4]
            if (
                mid2 == "이"
                and tags[i + 3] in {"VCP", "VCN"}
                and tags[i + 4] in ending_tags
                and right2.startswith(follow_i_drop_prefixes)
            ):
                raw5 = _check_jaum_token(left + cop + right + mid2 + right2)
                good5 = _check_jaum_token(good + right2)
                if raw5 != good5 and raw5 in tok:
                    tok = tok.replace(raw5, good5, 1)
                    continue
                # Fallback when first half is already shortened:
                #   걸까+이+라는 -> 걸까라는
                raw5b = _check_jaum_token(good + mid2 + right2)
                if raw5b != good5 and raw5b in tok:
                    tok = tok.replace(raw5b, good5, 1)
                    continue

        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_copula_i_drop_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Copula ㅣ 탈락 for vowel-final stems:
      X+이+라도 -> X라도
      X+이+라면 -> X라면
      X+이+라서 -> X라서
      X+이+니   -> X니
      X+이+며   -> X며
      X+이+ㄴ가 -> Xㄴ가

    Apply only with morpheme/POS evidence:
      ... + 이(VCP/VCN) + E*
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    right_prefixes = (
        "에요",
        "든지",
        "라고",
        "구요",
        "군요",
        "라도",
        "라면",
        "라서",
        "라는",
        "란",
        "라",
        "야",
        "지",
        "지만",
        "면",
        "니",
        "고",
        "로다",
        "냐",
        "다",
        "ㄴ",
        "는",
        "ㄹ까",
        "ㄴ가",
        "는가",
        # Endings that drop the copula in every corpus occurrence (건 3:0,
        # 든지 18:0, 죠 13:0, 냐 9:0, ...). Variant endings like 다/고/ㄴ데 are
        # deliberately absent: the engine keeps 이 there and the generator adds
        # the contracted form, so exact tracks the commoner gold.
        "건",
        "든지",
        "죠",
        "냐",
        "라니",
        "라며",
        "라든",
        "구요",
        "지요",
        "냐고",
        "든",
        "구",
    )

    for i in range(n - 2):
        left = parts[i]
        cop = parts[i + 1]
        right = parts[i + 2]
        if not left or not right:
            continue
        # If the token immediately before copula is closing punctuation/quote
        # (SS or SYMBOL), evaluate applicability from the nearest previous
        # lexical morpheme.
        left_eval = left
        left_eval_tag = tags[i]
        # A trailing symbol run — quotes, or a parenthesized aside like
        # 하얄라(23) — is not pronounced as part of the host, so the coda
        # decision walks back to the nearest hangul morpheme.
        left_is_quote_marker = left_eval_tag in {"SS", "SYMBOL", "SN", "SL", "SW", "SH", "SF"}
        if left_is_quote_marker:
            j = i - 1
            while j >= 0 and tags[j] in {"SS", "SYMBOL", "SN", "SL", "SW", "SH", "SF"}:
                j -= 1
            if j < 0:
                continue
            left_eval = parts[j]
            left_eval_tag = tags[j]
        # Preserve post-ending case particles after ...인가/는가
        # (e.g., 어디+이+ㄴ가+에서 -> 어딘가에서, not 어딘가서).
        # This must run before the generic ...이+ㄴ/는 skip below.
        if (not left_is_quote_marker) and i + 3 < n and right.startswith(("ㄴ가", "는가")):
            nxt = parts[i + 3]
            nxt_tag = tags[i + 3]
            if nxt and nxt_tag == "JKB" and nxt.startswith("에"):
                raw4 = _check_jaum_token(left + cop + right + nxt)
                # Keep copula after coda-final stems (e.g., 무엇+이+ㄴ가+에 -> 무엇인가에),
                # but allow contraction after vowel-final stems (e.g., 어디+이+ㄴ가+에서 -> 어딘가에서).
                # Match the untouched concatenation only: replacing a naively-merged
                # prediction that covers part of it splices in the target and
                # strands the tail (어디인가에 -> 어딘가에 + 에).
                l_cho4, _, l_jong4 = decompose(left_eval[-1]) if left_eval else ("", "", "")
                if l_cho4 and l_jong4 == " ":
                    good4 = _check_jaum_token(left + right + nxt)
                else:
                    good4 = raw4
                if raw4 != good4 and raw4 in tok:
                    tok = tok.replace(raw4, good4, 1)
                    continue

        # Keep explicit 이+ㄴ... forms (인/인데/인지/인가/는가) uncontracted.
        # Example: 수도+이+ㄴ -> 수도인 (not 수돈). The engine emits the
        # uncontracted form; the contracted variants live in the generator, so
        # exact accuracy tracks the more common gold and accepted still matches.
        if right.startswith(("ㄴ", "는")):
            continue
        # Skip standalone jamo nominal/adnominal markers (e.g., ETN 'ㅁ').
        # They are not lexical stems for copula i-drop.
        if left_eval in {"ㅁ", "ㄴ", "ㄹ", "ㅂ"} and left_eval_tag in {"ETN", "ETM"}:
            continue
        # Handle 터이다 short forms in a dedicated rule.
        if left_eval == "터" and left_eval_tag == "NNB":
            continue
        if cop != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] not in ending_tags:
            continue
        if not right.startswith(right_prefixes):
            continue

        l_cho, _, l_jong = decompose(left_eval[-1])
        # Drop only after vowel-final stem.
        if not l_cho or l_jong != " ":
            continue

        # A host written with a leading jamo (하+ㄴ다+이+라는) has already been
        # merged in the token, so matching on the raw morpheme string would look
        # for ㄴ다이라는 inside 한다이라는 and miss. Pull in what precedes it.
        host = left
        j = i
        while j > 0 and host and is_jaum(host[0]):
            j -= 1
            host = parts[j] + host
        host = _check_jaum_token(host)
        left = host

        raw = _check_jaum_token(left + cop + right)
        # ...이+에요 is normalized to ...예요 (not ...에요).
        if right.startswith("에요"):
            good = _check_jaum_token(left + "예요" + right[2:])
        elif left == "왜" and right.startswith("냐"):
            good = _check_jaum_token(left + right)
        else:
            good = _check_jaum_token(left + right)

        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_teo_ida_short_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Lexicalized short forms for bound noun 터 + copula:
      터+이+ㄴ데 -> 텐데
      터+이+니까 -> 테니까
      터+이+니 -> 테니
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    follow_i_drop_prefixes = ("라고", "라도", "라면", "라서", "라는", "란", "라")
    for i in range(n - 2):
        left = parts[i]
        cop = parts[i + 1]
        right = parts[i + 2]
        if left != "터" or tags[i] != "NNB":
            continue
        if cop != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] not in ending_tags:
            continue

        good = ""
        if right.startswith("ㄴ데"):
            good = "텐데" + right[2:]
        elif right.startswith("니까"):
            good = "테니까" + right[2:]
        elif right.startswith("니"):
            good = "테니" + right[1:]
        elif right.startswith("지"):
            good = "테지" + right[1:]
        if not good:
            continue

        # Handle chained copula after 터이다 short forms:
        #   터+이+ㄴ데+이+라* -> 텐데+라*
        # (e.g., 터+이+ㄴ데+이+라고 -> 텐데라고)
        if i + 4 < n:
            mid2 = parts[i + 3]
            right2 = parts[i + 4]
            if (
                mid2 == "이"
                and tags[i + 3] in {"VCP", "VCN"}
                and tags[i + 4] in ending_tags
                and right2.startswith(follow_i_drop_prefixes)
            ):
                raw5 = _check_jaum_token(left + cop + right + mid2 + right2)
                good5 = _check_jaum_token(good + right2)
                if raw5 != good5 and raw5 in tok:
                    tok = tok.replace(raw5, good5, 1)
                    continue
                # Fallback for already-shortened first half (e.g., 텐데이라고 -> 텐데라고)
                raw5b = _check_jaum_token(good + mid2 + right2)
                if raw5b != good5 and raw5b in tok:
                    tok = tok.replace(raw5b, good5, 1)
                    continue

        raw = _check_jaum_token(left + cop + right)
        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_copula_i_eot_contraction_with_context(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Copula contraction:
      X+이+었... -> X+였...
      X+이+어요  -> X+예요 / X+이에요

    Apply only when:
      - middle morpheme is 이(VCP/VCN)
      - following morpheme is E* starting with 어/었
      - for 어/었 contractions, X ends with a vowel
        (to avoid coda-final cases like 학생이었...)
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    if n < 3:
        return tok

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    for i in range(n - 2):
        left = parts[i]
        cop = parts[i + 1]
        right = parts[i + 2]
        if not left or not right:
            continue
        if cop != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] not in ending_tags:
            continue
        if not right.startswith(("어", "었")):
            continue

        l_cho, _, l_jong = decompose(left[-1])
        if not l_cho:
            continue

        if right.startswith("었"):
            if l_jong != " ":
                continue
            merged = "였" + right[1:]
        elif right.startswith("어요"):
            # Copula polite form:
            # - vowel-final stem:   ...이+어요 -> ...예요
            # - consonant-final stem: ...이+어요 -> ...이에요
            if l_jong == " ":
                merged = "예요" + right[2:]
            else:
                merged = "이에요" + right[2:]
        else:
            if l_jong != " ":
                continue
            merged = "여" + right[1:]
        good = _check_jaum_token(left + merged)
        raw = _check_jaum_token(left + cop + right)

        if raw != good and raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok


def rule_aux_jieo_contraction(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """
    Auxiliary contraction for ...지+어 patterns (보조용언 VX context):
      ...지어   -> ...져
      ...지어요 -> ...져요
      ...지었   -> ...졌

    When morpheme parts are available, apply only for explicit boundary:
      지(VX) + 어/었(E*)
    This avoids over-contraction on forms like:
      짓+어+지+ㄴ -> 지어진 (not 져진)
    """
    if not tok or not pos_token:
        return tok
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    if "VX" not in tags:
        return tok

    if morph_parts:
        parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
        n = min(len(parts), len(tags))
        ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
        for i in range(n - 1):
            if parts[i] != "지" or tags[i] != "VX":
                continue
            if tags[i + 1] not in ending_tags:
                continue
            if not parts[i + 1].startswith(("어", "었")):
                continue
            # Replace at this boundary only. A blind token-wide replace would
            # also hit a ㅅ-irregular stem earlier in the eojeol: the base merge has
            # already collapsed 지+었 in 짓+어+지+었+다, leaving 지어졌다, and the
            # surviving 지어 is 짓+어, which must stay (지어졌다, not 져졌다).
            raw = "지" + parts[i + 1]
            if raw.startswith("지어요"):
                good = "져요" + raw[3:]
            elif raw.startswith("지었"):
                good = "졌" + raw[2:]
            else:
                good = "져" + raw[2:]
            at = tok.rfind(raw)
            if at >= 0:
                tok = tok[:at] + good + tok[at + len(raw):]
            return tok
        return tok

    tok = tok.replace("지어요", "져요")
    tok = tok.replace("지었", "졌")
    tok = tok.replace("지어", "져")
    return tok


def apply_alternation_rules(
    tok: str,
    skip_l_drop: bool = False,
    skip_semivowel: bool = False,
    skip_eu_drop: bool = False,
    pos_token: str = "",
    morph_parts=None,
) -> str:
    """
    Add your custom rules here.
    This function should be idempotent when no further changes are possible.
    """
    tok = rule_l_idiomatic(tok, pos_token)
    if not skip_l_drop:
        tok = rule_l_drop(tok)
    tok = rule_d_irregular(tok)
    tok = rule_s_irregular(tok)
    tok = rule_b_irregular(tok)
    tok = rule_reo_irregular(tok, morph_parts, pos_token)
    tok = rule_reu_irregular(tok, morph_parts, pos_token)
    tok = rule_u_irregular_pu(tok)
    tok = rule_drop_aeo_before_nika_myeon(tok)
    if not skip_eu_drop:
        tok = rule_eu_drop(tok)
    tok = rule_ss_yo_to_eoyo(tok)
    if not skip_semivowel:
        tok = rule_semivowel_contraction(tok)
    tok = rule_ieyo_after_vowel(tok)
    tok = rule_ideunji_after_vowel(tok)
    tok = rule_irago_after_vowel(tok)
    return tok


def apply_alternation_rules_with_pos(tok: str, pos_token: str, morph_parts=None, skip_l_drop: bool = False) -> str:
    """
    POS-aware variant of the alternation rules.
    Apply all irregular rules only in predicate-like POS contexts.
    """
    if not _pos_is_predicate_like(pos_token):
        # Non-predicate context: keep only safe normalizations.
        tok = rule_geot_short_with_context(tok, pos_token, morph_parts)
        tok = rule_teo_ida_short_with_context(tok, pos_token, morph_parts)
        tok = rule_copula_i_eot_contraction_with_context(tok, pos_token, morph_parts)
        tok = rule_copula_i_drop_with_context(tok, pos_token, morph_parts)
        # 시+어요 -> 세요 also applies to nominal predicates (회사원+이+시+어요
        # -> 회사원이세요). The rule requires '시' to be tagged EP, so it stays
        # off lexical stems such as 마시+어요.
        tok = rule_si_eoyo_to_seyo_with_context(tok, pos_token, morph_parts)
        tok = rule_ieyo_after_vowel(tok)
        tok = rule_ideunji_after_vowel(tok)
        tok = rule_geo_ida_to_geoda_with_context(tok, pos_token, morph_parts)
        return tok
    tok = rule_geot_short_with_context(tok, pos_token, morph_parts)
    tok = rule_teo_ida_short_with_context(tok, pos_token, morph_parts)
    tok = rule_copula_i_eot_contraction_with_context(tok, pos_token, morph_parts)
    tok = rule_copula_i_drop_with_context(tok, pos_token, morph_parts)
    tok = rule_geo_ida_to_geoda_with_context(tok, pos_token, morph_parts)
    tok = rule_si_eoyo_to_seyo_with_context(tok, pos_token, morph_parts)
    tok = rule_ha_eo_contraction_with_context(tok, pos_token, morph_parts)
    tok = rule_preserve_lexical_hayeo(tok, morph_parts)
    tok = rule_ha_aya_aux_collapse(tok, pos_token, morph_parts)
    tok = rule_ha_omission_after_aya_before_get(tok, pos_token, morph_parts)
    tok = rule_ae_irregular_with_context(tok, pos_token, morph_parts)
    tok = rule_eu_drop_with_context(tok, pos_token, morph_parts)
    tok = rule_semivowel_contraction_with_context(tok, pos_token, morph_parts)
    tok = rule_drop_ao_before_formal_ending_with_context(tok, pos_token, morph_parts)
    tok = apply_alternation_rules(
        tok, skip_l_drop=skip_l_drop, skip_semivowel=True, skip_eu_drop=True,
        pos_token=pos_token, morph_parts=morph_parts,
    )
    tok = rule_aux_jieo_contraction(tok, pos_token, morph_parts)
    return tok




def _merge_h_stem_with_ae(stem: str, ending: str) -> str:
    """
    Merge ㅎ-irregular stem + 아/어/았/었 group.

    Examples:
      파랗 + 어   -> 파래
      파랗 + 았   -> 파랬
      그렇 + 어   -> 그래
      어떻 + 어서 -> 어때서
      뿌옇 + 어   -> 뿌예
    """
    if not stem or not ending:
        return stem + ending
    if not (ending.startswith("아") or ending.startswith("어") or ending.startswith("았") or ending.startswith("었")):
        return stem + ending

    l_cho, l_jung, l_jong = decompose(stem[-1])
    if not l_cho or l_jong != "ㅎ":
        return stem + ending

    if any(stem.endswith(s) for s in H_IRREGULAR_AE_EXCEPT_STEMS):
        new_jung = "ㅐ"
    elif l_jung == "ㅏ":
        new_jung = "ㅐ"
    elif l_jung == "ㅓ":
        new_jung = "ㅔ"
    elif l_jung == "ㅕ":
        # Example: 뿌옇 + 어 -> 뿌예
        new_jung = "ㅖ"
    elif l_jung == "ㅑ":
        # Example: 하얗 + 아 -> 하얘
        new_jung = "ㅒ"
    else:
        return stem + ending

    _, _, e_jong = decompose(ending[0])
    merged = compose(l_cho, new_jung, e_jong)
    return stem[:-1] + merged + ending[1:]




def rule_h_irregular(tok: str, morph_parts) -> str:
    """
    Apply ㅎ irregular using morpheme boundaries from CMOR.

    We keep this lexicalized to avoid touching regular ㅎ stems (e.g., 좋다).
    """
    if not tok or not morph_parts:
        return tok

    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    for i, stem in enumerate(parts):
        if not any(stem.endswith(s) for s in H_IRREGULAR_STEMS):
            continue
        if i + 1 >= len(parts):
            continue

        ending = parts[i + 1]
        # ㅎ also drops before 시 and before ㄴ-initial endings, without the
        # vowel change that 아/어 triggers: 어떻+시+어요 -> 어떠세요,
        # 어떻+냐고 -> 어떠냐고.
        if ending.startswith(("시", "냐", "니")):
            s_cho, s_jung, s_jong = decompose(stem[-1])
            if not s_cho or s_jong != "ㅎ":
                continue
            good = stem[:-1] + compose(s_cho, s_jung, " ") + ending
        else:
            good = _merge_h_stem_with_ae(stem, ending)
        if good == stem + ending:
            continue

        raw = stem + ending
        if raw in tok:
            tok = tok.replace(raw, good, 1)

    return tok








def rule_harmony_after_past(tok: str, pos_token: str, morph_parts) -> str:
    """
    After 았/었(EP) an 아-initial ending surfaces as 어.

      하+았+아야 -> 했어야   (not 했아야)
      자+았+아요 -> 잤어요   (not 잤아요)

    The corpus writes the ending with 어 in 2,412 eojeols and with 아 in 2, so
    the 아 spellings are annotation slips rather than a competing convention.
    """
    if not tok or not pos_token or not morph_parts:
        return tok

    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))

    for i in range(n - 1):
        if parts[i] not in {"았", "었"} or tags[i] != "EP":
            continue
        ending = parts[i + 1]
        if not ending:
            continue
        e_cho, e_jung, e_jong = decompose(ending[0])
        if e_cho != "ㅇ" or e_jung != "ㅏ":
            continue
        good = compose("ㅇ", "ㅓ", e_jong) + ending[1:]
        if ending in tok:
            tok = tok.replace(ending, good, 1)
    return tok

















BOUNDARY_PRED_TAGS = {"VV", "VA", "VX", "XSV", "XSA"}
BOUNDARY_ENDING_TAGS = {"EP", "EF", "EC", "ETN", "ETM", "NA"}


def _merge_vowel_pair(left: str, right: str) -> str:
    """Merge a same-family vowel pair at a known site: 가+아야 -> 가야, 하+아야 -> 해야."""
    if not left or not right:
        return left + right
    l_cho, l_v, l_jong = decompose(left[-1])
    r_cho, r_v, r_jong = decompose(right[0])
    if l_cho and l_jong == " " and r_cho == "ㅇ" and l_v in {"ㅏ", "ㅓ", "ㅐ", "ㅔ", "ㅕ"} and r_v in {"ㅏ", "ㅓ", "ㅕ"}:
        vowel = "ㅐ" if (l_cho == "ㅎ" and r_v in {"ㅏ", "ㅓ", "ㅕ"}) else l_v
        return left[:-1] + compose(l_cho, vowel, r_jong) + right[1:]
    return left + right


def rule_l_m_nominalizer(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """ㄹ-final stem + nominalizer ㅁ keeps both codas: 살+ㅁ -> 삶, 힘들+ㅁ -> 힘듦.

    The jamo merge writes the incoming ㅁ over the ㄹ coda (듬); the orthography
    stacks them (ㄻ).
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] not in {"VV", "VA", "VX", "XSV", "XSA"} or tags[i + 1] != "ETN":
            continue
        if not parts[i] or not parts[i + 1].startswith("ㅁ"):
            continue
        cho, jung, jong = decompose(parts[i][-1])
        if not cho or jong != "ㄹ":
            continue
        wrong = parts[i][:-1] + compose(cho, jung, "ㅁ")
        fixed = parts[i][:-1] + compose(cho, jung, "ㄻ")
        if wrong in tok:
            tok = tok.replace(wrong, fixed, 1)
    return tok


# Compound predicates annotated decomposed (어간 + 아/어(EC) + VV/VX). Which
# spelling the boundary takes is lexical, and 표준국어대사전 headwords decide it
# generally instead of a hand list:
#   보존형이 표제어           자+아+내 -> 자아내다, 깨+어+나 -> 깨어나다
#   보존형이 본말/준말 쌍      내+어+놓 -> 내놓다 (usage contracts; both allowed)
#   재표기형만 표제어 (제15항)  들+어+나 -> 드러나다, 부수+어+지 -> 부서지다
#   어느 쪽도 아님            가+아+보 -> 가보 (default same-vowel deletion)
_COMPOUND_LINK_VOWEL = {"아": "ㅏ", "어": "ㅓ"}
_COMPOUND_LEXICON = None


def _compound_lexicon():
    global _COMPOUND_LEXICON
    if _COMPOUND_LEXICON is None:
        from ..lexicon import bonmal_junmal, compound_predicates

        _COMPOUND_LEXICON = (compound_predicates(), frozenset(bonmal_junmal()))
    return _COMPOUND_LEXICON


def _compound_run_spelling(stem: str, eo: str, nxt: str):
    """The dictionary-backed spelling of stem+eo before nxt, or None for default.

    Returns the joined form (자아) to preserve, a respelled form (드러) to
    substitute, or None when no headword overrides the default deletion.
    """
    if not stem or eo not in _COMPOUND_LINK_VOWEL or not nxt:
        return None
    table, bonmal = _compound_lexicon()
    entries = table.get((stem, eo, nxt))
    if not entries:
        return None
    kinds = {kind for _spelling, kind in entries}
    if "preserve" in kinds:
        # A registered 본말 with a 준말 pair (내어놓다~내놓다) contracts in use;
        # the pair generator supplies the full form as an alternative.
        if stem + eo + nxt + "다" in bonmal:
            return None
        return stem + eo
    for spelling, kind in entries:
        if kind == "respell":
            return spelling
    return None


def _compound_run_at(parts, tags, i):
    """(stem, eo, nxt) when i starts a decomposed compound-predicate run."""
    if i + 2 >= min(len(parts), len(tags)):
        return None
    if tags[i] not in {"VV", "VA"} or tags[i + 1] != "EC" or tags[i + 2] not in {"VX", "VV"}:
        return None
    return parts[i], parts[i + 1], parts[i + 2]


def rule_compound_respell(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """Rewrite a decomposed compound to its lexicalized spelling (제15항)."""
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 2):
        run = _compound_run_at(parts, tags, i)
        if not run:
            continue
        stem, eo, _nxt = run
        spelling = _compound_run_spelling(*run)
        joined = stem + eo
        if spelling and spelling != joined and joined in tok:
            tok = tok.replace(joined, spelling, 1)
    return tok


def _is_preserved_compound(parts, tags, i) -> bool:
    """The boundary at i joins a registered compound's linking vowel."""
    run = _compound_run_at(parts, tags, i)
    if not run:
        return False
    return _compound_run_spelling(*run) == run[0] + run[1]


def rule_boundary_merge(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """Vowel merging at stem/ending boundaries, replacing the naive base pass.

    A whole-string vowel merge did this indiscriminately, which is why the
    pipeline needed a stack of preserve-rules to undo mergers across particle,
    auxiliary-stem and copula boundaries (데+에 -> 데, 내리+어+앉 -> 내리얹,
    서+이+었 -> 섰, 아니+었 -> 아녔). Applying the same mergers only where a
    real stem meets a real ending needs no undoing.

      가+았+다      -> 갔다        (same-vowel deletion, obligatory)
      하+았+어요    -> 했어요      (ㅎ stem + 아/여 -> ㅐ)
      가지+었+다    -> 가졌다      (ㅣ + 었 -> ㅕㅆ)
      보+았+다      -> 봤다        (ㅗ/ㅜ/ㅚ + 았/었)
      학교+이+었    -> 학교였      (copula after a vowel-final host only)
      아니+었       -> unchanged   (VCN is not a merge site: corpus 24/26)
      자+아+내+었   -> 자아냈      (아+내 is ending+stem, not a site)
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        left, right = parts[i], parts[i + 1]
        if not left or not right:
            continue
        if tags[i + 1] not in BOUNDARY_ENDING_TAGS:
            continue
        if _is_preserved_compound(parts, tags, i):
            continue
        l_ch, r_ch = left[-1], right[0]
        l_cho, l_v, l_jong = decompose(l_ch)
        r_cho, r_v, r_jong = decompose(r_ch)
        if not l_cho or l_jong != " " or r_cho != "ㅇ":
            continue
        l_tag = tags[i]
        # The copula 이 is not a predicate stem; 이+었 fusion (학교였다 vs
        # 학교이었다) is the copula rule's call, not the generic boundary merge.
        if l_tag in {"VCP", "VCN"}:
            continue
        merged = None
        if l_tag in BOUNDARY_PRED_TAGS and l_v in {"ㅏ", "ㅓ", "ㅐ", "ㅔ", "ㅕ"} and r_v in {"ㅏ", "ㅓ", "ㅕ"}:
            vowel = "ㅐ" if (l_cho == "ㅎ" and r_v in {"ㅏ", "ㅓ", "ㅕ"}) else l_v
            merged = compose(l_cho, vowel, r_jong)
        elif l_v == "ㅣ" and r_v == "ㅓ" and r_jong == "ㅆ":
            allow = l_tag in BOUNDARY_PRED_TAGS or l_tag == "EP"
            if l_tag == "VCP":
                if i == 0 or not parts[i - 1]:
                    # Eojeol-initial copula: 이+었+습니다 is written 였습니다
                    # 16 times to 7 in the corpus.
                    allow = True
                else:
                    prev = parts[i - 1][-1]
                    p_cho, p_v, p_jong = decompose(prev)
                    if p_cho and p_v != " ":
                        # Hangul syllable host: merge only when vowel-final.
                        allow = p_jong == " "
                    elif p_cho:
                        # A jamo host (ETN ㅁ) gains a coda once merged.
                        allow = False
                    else:
                        # Symbol/digit host (2.9%+이+었, 146㎞+이+었): the
                        # corpus favors 였 11 to 8.
                        allow = True
            if allow:
                merged = compose(l_cho, "ㅕ", "ㅆ")
        elif l_tag in BOUNDARY_PRED_TAGS and l_v in {"ㅗ", "ㅜ", "ㅚ"} and r_jong == "ㅆ" and r_v in {"ㅏ", "ㅓ"}:
            merged = compose(l_cho, {"ㅗ": "ㅘ", "ㅜ": "ㅝ", "ㅚ": "ㅙ"}[l_v], "ㅆ")
        if merged is None:
            continue
        raw = l_ch + r_ch
        if raw in tok:
            tok = tok.replace(raw, merged, 1)
    return tok


def rule_ro_allomorph(tok: str, pos_token: str = "", morph_parts=None) -> str:
    """로(JKB) after a consonantal coda other than ㄹ surfaces as 으로.

    The annotation sometimes carries the post-vocalic allomorph on a
    consonant-final host (그것+로); concatenating it spells 그것로, which is not
    a written form. The particle is 으로 there (그것으로); after a vowel or ㄹ
    the bare 로 stands (학교로, 지하철로).
    """
    if not tok or not pos_token or not morph_parts:
        return tok
    parts = [p for p in morph_parts if p and p not in {"NULL", "ADD"}]
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"]
    n = min(len(parts), len(tags))
    for i in range(1, n):
        if not parts[i].startswith("로") or tags[i] != "JKB" or not parts[i - 1]:
            continue
        cho, _jung, jong = decompose(parts[i - 1][-1])
        if not cho or jong in {" ", "ㄹ"}:
            continue
        pattern = parts[i - 1] + parts[i]
        if pattern in tok:
            tok = tok.replace(pattern, parts[i - 1] + "으" + parts[i], 1)
    return tok


def realize_with_parts(tok: str, pos_token: str, morph_parts) -> str:
    """
    POS- and morpheme-aware realization.
    This keeps the base merge behavior but restores over-contracted stem-internal
    forms for ...어나 lexical stems.
    """
    tags = [t.strip() for t in pos_token.split("+") if t.strip() and t != "NULL"] if pos_token else []
    parts = [p for p in (morph_parts or []) if p and p not in {"NULL", "ADD"}]
    # Safe noun-side contraction (NP+JKG) should work even without E* endings.
    tok = rule_ro_allomorph(tok, pos_token, morph_parts)
    tok = rule_np_eui_short_with_context(tok, pos_token, morph_parts)
    tok = rule_nugu_ga_short_with_context(tok, pos_token, morph_parts)
    tok = rule_na_ga_short_with_context(tok, pos_token, morph_parts)
    tok = rule_mwo_inga_short_with_context(tok, pos_token, morph_parts)
    tok = rule_nugu_inga_short_with_context(tok, pos_token, morph_parts)
    tok = rule_mueot_r_short_with_context(tok, pos_token, morph_parts)
    tok = rule_geot_i_short_with_context(tok, pos_token, morph_parts)
    tok = rule_geot_short_with_context(tok, pos_token, morph_parts)
    tok = rule_de_e_da_with_context(tok, pos_token, morph_parts)
    tok = rule_b_stem_u_annotated(tok, pos_token, morph_parts)
    tok = rule_copula_i_haplology(tok, pos_token, morph_parts)
    tok = rule_copula_drop_before_yamallo(tok, pos_token, morph_parts)
    has_ending = any(tag in {"EP", "EF", "EC", "ETN", "ETM"} for tag in tags)
    if not has_ending:
        return tok

    # Apply before the base contraction so forms like 하아ㅂ니다 -> 합니다
    # are normalized before they collapse to 햅니다.
    tok = rule_drop_ao_before_formal_ending_with_context(tok, pos_token, morph_parts)

    # Apply regular ㄹ-drop from morpheme/POS boundaries before the base merge.
    # This avoids both noun over-application and post-merge false drops
    # on ㄷ-irregular sources (e.g., 듣+으+니 -> 들으니, not 드니).
    tok = rule_l_drop_with_parts(tok, pos_token, morph_parts)
    tok = rule_ha_eul_to_hal_with_context(tok, pos_token, morph_parts)

    # Work around the base pass's over-contraction for some ㅂ-irregular forms
    # (e.g., 어렵어요 -> 어려워, 어렵어지어 -> 어려워).
    tok = rule_b_irregular(tok)

    tok = rule_harmony_after_past(tok, pos_token, morph_parts)
    tok = rule_l_m_nominalizer(tok, pos_token, morph_parts)
    tok = rule_compound_respell(tok, pos_token, morph_parts)
    tok = rule_boundary_merge(tok, pos_token, morph_parts)
    tok = rule_h_irregular(tok, morph_parts)
    if not tok:
        return tok
    # ㄹ 탈락 is handled above via rule_l_drop_with_parts.
    return apply_alternation_rules_with_pos(tok, pos_token, morph_parts, skip_l_drop=True)


def realize_with_pos(tok: str, pos_token: str) -> str:
    """
    POS-aware realization = the base vowel merge + this module's POS-aware rules.
    """
    return realize_with_parts(tok, pos_token, [])
