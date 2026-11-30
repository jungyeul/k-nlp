"""Accepted realizations of one eojeol, given its alternation labels.

Ported from `src/reconstruct/rule/eojeol_accuracy_breakdown.py`. The benchmark
anchored these on the observed gold; the anchor is now a parameter, so the
library can pass its own realization instead.

`ksurf.variants` composes the relations that no label covers.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from dataclasses import dataclass

from typing import Dict, List, Sequence, Set, Tuple

from .rules import realize as _rules
from .rules.jamo import (
    check_jaum_token,
    compose,
    decompose,
    is_jaum,
    merge_two_token,
)

CONTROL_MORPHS = frozenset({"NULL", "ADD"})


def _call(fn, *args):
    return fn(*args)



# User policy: treat these rule labels as potential "multiple valid answers"
# in wrong-case analysis (without changing core exact-match metrics yet).
MULTI_ANSWER_RULE_LABELS = {
    "ㅣ 탈락",
    "여 불규칙",
    "하다 축약",
    "반모음화",
    "시어요 축약",
    "것 준말",
    "되어 준말",
    "나/저/너+의 준말",
    "그것이 준말",
    "나/너에게 준말",
    "자기의 준말",
    "원하지 준말",
    "무엇+이+ㄴ가 준말",
    "무엇+ㄹ 축약",
    "것+이 준말",
    "말아 준말",
    "어 탈락",
    # Present in the benchmark's local set but not the base one; they are
    # multi-answer just the same.
    "터이다 축약",
    "나/저/너+의 준말",
    "나/너에게 준말",
    "누구+가 준말",
    "무엇+이+ㄴ가 준말",
    "하 준말",
    "말아 준말",
}


STRICT_I_DROP_PREFIXES = ("라고", "라는", "란", "라서", "라도", "라면", "라야")


ENDING_TAGS = {"EP", "EF", "EC", "ETN", "ETM", "NA"}


def split_morph_parts(cmor_token: str) -> List[str]:
    return [p.strip() for p in cmor_token.split("+") if p.strip() and p.strip() not in CONTROL_MORPHS]


def split_tags(cpos_token: str) -> List[str]:
    return [t.strip() for t in cpos_token.split("+") if t.strip() and t.strip() != "NULL"]


def _is_strict_i_drop_case(cmor_token: str, cpos_token: str) -> bool:
    """
    Split ㅣ 탈락 into strict vs multi-answer candidates.
    Strict i-drop (must drop '이') patterns from user-provided cases:
      ... + 이(VCP/VCN) + {라고,라는,란,라서,라도,라면,라야}

    Special-case:
      거(NNB)+이+야 -> 거야  (strict)
      거(NNB)+이+다 -> 거다  (strict)
      후(NNG)+이+면 -> 후면  (strict)
      뭐(NP)+이+니 -> 뭐니 (strict)
      뭐(NP)+이+ㄴ가/는가 -> 뭔가 (strict)
      재미있+게 -> 재밌게 (strict for the observed contracted target)
    but keep other ...+이+야 (e.g., 나스티+이+야) as non-strict.
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    if n >= 2 and parts[0] == "재미있" and tags[0] in {"VA", "VV"} and tags[1] in ENDING_TAGS:
        return True
    if n < 3:
        return False

    for i in range(n - 2):
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        right = parts[i + 2]
        left = parts[i]
        left_tag = tags[i]
        if tags[i + 2] == "JX" and right.startswith("야말로"):
            return True
        if tags[i + 2] not in ENDING_TAGS:
            continue
        if right.startswith("다"):
            if left == "거" and left_tag == "NNB":
                return True
            continue
        if right.startswith("니"):
            if left == "뭐" and left_tag == "NP":
                return True
            continue
        if right.startswith(("ㄴ가", "는가")):
            if left == "뭐" and left_tag == "NP":
                return True
            continue
        if right.startswith("면"):
            if left == "후":
                return True
            continue
        if right.startswith(("구나", "건")):
            return True
        if right.startswith("었"):
            return True
        if right.startswith("야말로"):
            return True
        if right.startswith("야"):
            if left == "거" and left_tag == "NNB":
                return True
            continue
        # Split form: ...+이+라+든가 -> ...라든가
        if right == "라" and i + 3 < n:
            nxt = parts[i + 3]
            nxt_tag = tags[i + 3]
            if nxt_tag == "JX" and nxt.startswith("든가"):
                return True
        if right.startswith(STRICT_I_DROP_PREFIXES):
            return True
    return False


def _is_strict_ha_contraction_case(cmor_token: str, cpos_token: str) -> bool:
    """
    Split '하다 축약' into strict vs multi-answer candidates.

    Strict (non-multi) cases:
      - 하 + 어/었...
        e.g., 하+어 -> 해, 하+어서 -> 해서, 하+었+어요 -> 했어요
      - ... + 아야 + 하 + 겠...
        e.g., 가+아야+하+겠+어요 -> 가야겠어요
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    if n < 2:
        return False

    ha_tags = {"VV", "VA", "VX", "XSV", "XSA"}

    for i in range(n - 1):
        left = parts[i]
        if tags[i] not in ha_tags:
            continue
        if tags[i + 1] not in ENDING_TAGS:
            continue
        right = parts[i + 1]
        # Cover both segmented and fused shapes:
        #   하+어/었...
        #   강하+어서, 솔직하+어서, 피곤하+었...
        if right.startswith(("어", "었")) and (left == "하" or left.endswith("하")):
            return True

    for i in range(n - 2):
        if tags[i] not in ENDING_TAGS or not parts[i].startswith("아야"):
            continue
        if parts[i + 1] != "하" or tags[i + 1] not in ha_tags:
            continue
        if tags[i + 2] in ENDING_TAGS and parts[i + 2].startswith("겠"):
            return True

    return False


def _is_strict_semivowel_case(cmor_token: str, cpos_token: str) -> bool:
    """
    Split '반모음화' into strict vs multi-answer candidates.

    Strict (non-multi) cases from user policy:
      1) ...(말음 '오') + 아... -> ...와...
         e.g., 오+아요 -> 와요, 나오+아 -> 나와, 돌아오+아서 -> 돌아와서
         (오아 계열만 strict; 오았 계열은 multi 허용)
      2) ...(말음 '우') + 어... -> ...워...
         e.g., 배우+어야 -> 배워야, 세우+어야 -> 세워야
         (우어 계열만 strict; 우었 계열은 multi 허용)
      2-1) 오+았..., 우+었... are strict only for bare stems 오/우.
           e.g., 오+았 -> 왔 (strict), 우+었 -> 웠 (strict)
           but 보+았/주+었 are multi-allowed (보았다/봤다, 주었다/줬다).
      3) 거(NNB)+이(VCP)+에요(EF) -> 거예요
         e.g., 거+이+에요 -> 거예요 (거이에요 is treated as strict wrong)
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    if n < 2:
        return False

    for i in range(n - 1):
        left = parts[i]
        right = parts[i + 1]
        if tags[i] not in {"VV", "VA", "VX", "XSV", "XSA"}:
            continue
        if tags[i + 1] not in ENDING_TAGS:
            continue
        # strict for ...오 + 아...
        if not left:
            continue
        if left.endswith("오") and right.startswith("아"):
            return True
        if left == "오" and right.startswith("았"):
            return True

        # strict for ...우 + 어...
        if left.endswith("우") and right.startswith("어"):
            return True
        if left == "우" and right.startswith("었"):
            return True

    # 거+이+에요 -> 거예요 (strict)
    if n >= 3:
        for i in range(n - 2):
            if parts[i] != "거" or tags[i] != "NNB":
                continue
            if parts[i + 1] != "이" or tags[i + 1] != "VCP":
                continue
            if tags[i + 2] not in ENDING_TAGS:
                continue
            if parts[i + 2].startswith("에요"):
                return True
    return False


def _is_strict_geot_short_case(cmor_token: str, cpos_token: str) -> bool:
    """
    Split '것 준말' into strict vs multi-answer candidates.

    Strict case:
      거(NNB)+이(VCP/VCN)+죠(EF) -> 거죠

    The expanded surface '거이죠' is not accepted as a natural variant here.
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    if n < 3:
        return False

    for i in range(n - 2):
        if parts[i] != "거" or tags[i] != "NNB":
            continue
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] not in ENDING_TAGS:
            continue
        if parts[i + 2].startswith("죠"):
            return True
    return False


def _is_geot_ilkka_i_ra_series(cmor_token: str, cpos_token: str) -> bool:
    """
    Detect:
      것+이+ㄹ까+이+라...
    e.g., 것+이+ㄹ까+이+라는 -> 걸까라는
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    if n < 5:
        return False

    for i in range(n - 4):
        if parts[i] != "것" or tags[i] != "NNB":
            continue
        if parts[i + 1] != "이" or tags[i + 1] != "VCP":
            continue
        if tags[i + 2] not in ENDING_TAGS or not parts[i + 2].startswith("ㄹ까"):
            continue
        if parts[i + 3] != "이" or tags[i + 3] != "VCP":
            continue
        if tags[i + 4] not in ENDING_TAGS or not parts[i + 4].startswith("라"):
            continue
        return True
    return False


def _call_rule(tok: str, cpos_token: str, morph_parts: List[str], *fn_names: str) -> str:
    """
    Call first available rule function from the loaded mine module.
    Supports signatures:
      fn(tok)
      fn(tok, cpos)
      fn(tok, cpos, parts)
    """
    module = _rules
    if module is None:
        return tok
    for name in fn_names:
        fn = getattr(module, name, None)
        if not callable(fn):
            continue
        try:
            return fn(tok, cpos_token, morph_parts)
        except TypeError:
            try:
                return fn(tok, cpos_token)
            except TypeError:
                try:
                    return fn(tok)
                except Exception:
                    return tok
        except Exception:
            return tok
    return tok


def _apply_i_drop_rule(tok: str, cpos_token: str, morph_parts: List[str]) -> str:
    for fn in (
        "rule_ideunji_after_vowel",
        "rule_irago_after_vowel",
        "rule_geo_ida_to_geoda_with_context",
        "rule_teo_ida_short_with_context",
        "rule_copula_i_drop_with_context",
        "rule_ieyo_after_vowel",
    ):
        tok = _call_rule(tok, cpos_token, morph_parts, fn)
    return tok


def _apply_yeo_irregular_full(tok: str) -> str:
    """
    여 불규칙 (full form side):
      하아/하어 -> 하여
      하았/하었 -> 하였
    """
    if not tok:
        return tok
    tok = tok.replace("하았", "하였")
    tok = tok.replace("하었", "하였")
    tok = tok.replace("하아", "하여")
    tok = tok.replace("하어", "하여")
    return tok


def _apply_hayeo_contraction(tok: str) -> str:
    """
    Contract 하여/하였 -> 해/했.
    """
    if not tok:
        return tok
    tok = tok.replace("하였", "했")
    tok = tok.replace("하여", "해")
    return tok


def _normalize_hayeo_surface_candidate(tok: str) -> str:
    """
    Normalize intermediate 하다/여-irregular strings before exposing accepted forms.

    The rule pipeline may produce partial-composition artifacts such as 해어,
    해여, or 해야아요 when 하+어/아 and 하다 contraction are composed in
    different orders. These are not valid accepted surfaces.
    """
    if not tok:
        return tok
    tok = _apply_yeo_irregular_full(tok)
    replacements = (
        ("해야아요", "해야해요"),
        ("해야여요", "해야해요"),
        ("해야았", "해야했"),
        ("해야었", "해야했"),
        ("해었", "했"),
        ("해였", "했"),
        ("해어", "해"),
        ("해여", "해"),
    )
    for bad, good in replacements:
        tok = tok.replace(bad, good)
    return tok


def _is_hangul_syllable(ch: str) -> bool:
    return len(ch) == 1 and 0xAC00 <= ord(ch) <= 0xD7A3


def _is_prohibitive_mal_a(cmor_token: str, cpos_token: str) -> bool:
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] == "말" and parts[i + 1] == "아" and tags[i] == "VX" and tags[i + 1] == "EF":
            return True
    return False


def _prev_hangul_has_no_jong(tok: str, start_idx: int) -> bool:
    """
    Find nearest previous Hangul syllable (skipping punctuation/quotes/symbols)
    and return True iff it has no final consonant.
    """
    module = _rules
    decompose_fn = getattr(module, "decompose", None) if module is not None else None

    j = start_idx - 1
    while j >= 0:
        ch = tok[j]
        if _is_hangul_syllable(ch):
            if callable(decompose_fn):
                try:
                    cho, _, jong = decompose_fn(ch)
                    return bool(cho) and jong == " "
                except Exception:
                    pass
            return ((ord(ch) - 0xAC00) % 28) == 0
        # For non-Hangul alnum context (e.g., 182cm이에요), allow contraction.
        if ch.isalnum():
            return True
        j -= 1
    return False


def _apply_copula_i_semivowel_contraction(tok: str) -> str:
    """
    Copula-side semivowel contraction for multi-answer allowance:
      ...이+에요/어서/어도/어야/어/었... -> ...예요/여서/여도/여야/여/였...

    Applies only when the nearest previous Hangul syllable has no jong.
    """
    if not tok:
        return tok

    patterns = (
        ("이어요", "여요"),
        ("이에요", "예요"),
        ("이어서", "여서"),
        ("이어도", "여도"),
        ("이어야", "여야"),
        ("이었", "였"),
        ("이어", "여"),
    )

    out = []
    i = 0
    n = len(tok)
    while i < n:
        changed = False
        for src, dst in patterns:
            if tok.startswith(src, i) and _prev_hangul_has_no_jong(tok, i):
                out.append(dst)
                i += len(src)
                changed = True
                break
        if changed:
            continue
        out.append(tok[i])
        i += 1
    return "".join(out)


def _iter_copula_i_single_ops(tok: str) -> List[Tuple[int, str, str]]:
    """
    Return single-step copula-i semivowel contraction operations as
    (start_index, src, dst), one per match.
    """
    if not tok:
        return []
    patterns = (
        ("이어요", "여요"),
        ("이에요", "예요"),
        ("이어서", "여서"),
        ("이어도", "여도"),
        ("이어야", "여야"),
        ("이었", "였"),
        ("이어", "여"),
    )
    ops: List[Tuple[int, str, str]] = []
    i = 0
    n = len(tok)
    while i < n:
        matched = False
        for src, dst in patterns:
            if tok.startswith(src, i) and _prev_hangul_has_no_jong(tok, i):
                ops.append((i, src, dst))
                i += 1
                matched = True
                break
        if not matched:
            i += 1
    return ops


def _apply_copula_i_single_op(tok: str, op: Tuple[int, str, str]) -> str:
    start, src, dst = op
    if start < 0 or start >= len(tok):
        return tok
    if not tok.startswith(src, start):
        return tok
    return tok[:start] + dst + tok[start + len(src) :]


def _semivowel_boundary_replacement(
    tok: str,
    left: str,
    right: str,
    nxt: str,
    left_tag: str,
    right_tag: str,
) -> str:
    """
    One-boundary version of semivowel contraction (copied from
    realize.rule_semivowel_contraction_with_context logic).
    Returns transformed token if this boundary can be contracted.
    """
    module = _rules
    decompose_fn = getattr(module, "decompose", None) if module is not None else None
    compose_fn = getattr(module, "compose", None) if module is not None else None
    if not callable(decompose_fn) or not callable(compose_fn):
        return tok

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    l_cho, l_jung, l_jong = decompose_fn(left[-1])
    r_cho, r_jung, r_jong = decompose_fn(right[0])
    if not l_cho or r_cho != "ㅇ":
        return tok

    new_jung = ""
    if l_jung == "ㅣ" and r_jung == "ㅓ":
        if left == "아니" and right.startswith("었"):
            return tok
        allow_i_eo = len(left) >= 2
        if not allow_i_eo and left_tag in {"VV", "VA", "VX"}:
            if right.startswith(("어요", "어야", "어서", "어도", "었")):
                allow_i_eo = True
            elif right == "어":
                if nxt.startswith(("요", "야", "서", "도")):
                    allow_i_eo = True
                elif right_tag in {"EC", "EF", "ETN", "ETM", "NA"}:
                    allow_i_eo = True
        if not allow_i_eo and left_tag == "EP" and left == "시":
            allow_i_eo = True
        if not allow_i_eo:
            return tok
        new_jung = "ㅕ"
    elif l_jung == "ㅗ" and l_jong == " " and r_jung == "ㅏ":
        new_jung = "ㅘ"
    elif l_jung == "ㅜ" and l_jong == " " and r_jung == "ㅓ":
        if right.startswith(("었", "어요", "어야", "어서", "어도")):
            new_jung = "ㅝ"
        elif right == "어" and nxt.startswith(("야", "요", "서", "도")):
            new_jung = "ㅝ"
        elif right == "어" and right_tag in {"EC", "EF", "ETN", "ETM", "NA"}:
            new_jung = "ㅝ"
        else:
            return tok
    elif l_jung == "ㅚ" and l_jong == " " and r_jung == "ㅓ" and right.startswith(("어", "었")):
        # ㅚ + 어/었 -> ㅙ...
        # e.g., 되+었 -> 됐, 뵈+었 -> 뵀
        new_jung = "ㅙ"
    elif left.endswith("되") and l_jong == " " and r_jung == "ㅓ" and right.startswith(("어", "었")):
        new_jung = "ㅙ"
    elif left.endswith("놓") and l_jong == "ㅎ" and r_jung == "ㅏ" and right.startswith(("아", "았")):
        # 놓+아/았 -> 놔/놨
        new_jung = "ㅘ"
    else:
        return tok

    good = left[:-1] + compose_fn(l_cho, new_jung, r_jong) + right[1:]
    raw = _call(check_jaum_token, left + right)
    if raw != good and raw in tok:
        return tok.replace(raw, good, 1)
    return tok


def _generate_semivowel_variants(
    tok: str,
    cpos_token: str,
    morph_parts: List[str],
    max_states: int = 256,
) -> Set[str]:
    """
    Generate optional semivowel variants by independently applying
    each contractible point (morpheme boundary + copula-i sequence).
    This yields combinations such as:
      알리어주었다 -> {알리어주었다, 알려주었다, 알리어줬다, 알려줬다}
    """
    if not tok:
        return set()

    tags = [t.strip() for t in cpos_token.split("+") if t.strip() and t.strip() != "NULL"]
    n = min(len(morph_parts), len(tags))
    if n < 1:
        return {tok}

    # 오다 and its compounds always fuse: the dictionary conjugates 오다 와 and
    # 나오다 나와, against 보다 보아(봐), so an unfused 오아 is never a variant.
    for i in range(n - 1):
        if morph_parts[i].endswith("오") and tags[i] in {"VV", "VX"}:
            nxt = morph_parts[i + 2] if i + 2 < n else ""
            tok = _semivowel_boundary_replacement(tok, morph_parts[i], morph_parts[i + 1], nxt, tags[i], tags[i + 1])

    seen: Set[str] = {tok}
    queue: List[str] = [tok]
    while queue and len(seen) < max_states:
        cur = queue.pop(0)
        local_new: List[str] = []

        for i in range(n - 1):
            # A registered compound keeps its linking vowel (피어나다, not 펴나다).
            if _rules._is_preserved_compound(morph_parts, tags, i):
                continue
            left = morph_parts[i]
            right = morph_parts[i + 1]
            nxt = morph_parts[i + 2] if i + 2 < n else ""
            cand = _semivowel_boundary_replacement(cur, left, right, nxt, tags[i], tags[i + 1])
            if cand != cur:
                local_new.append(cand)

        for op in _iter_copula_i_single_ops(cur):
            cand = _apply_copula_i_single_op(cur, op)
            if cand != cur:
                local_new.append(cand)

        for cand in local_new:
            if cand in seen:
                continue
            seen.add(cand)
            if len(seen) >= max_states:
                break
            queue.append(cand)

    return seen


def _generate_pre_semivowel_seed_variants(
    tok: str,
    cpos_token: str,
    morph_parts: List[str],
) -> Set[str]:
    """
    Build extra seed forms before semivowel-optional expansion.
    Focus on duplicated-vowel boundary cleanup that often appears in CMOR join:
      ...사+아... -> ...사...
      ...서+어... -> ...서...
    (context-limited by morpheme boundaries and ending tags)
    """
    if not tok:
        return set()
    module = _rules
    decompose_fn = getattr(module, "decompose", None) if module is not None else None
    if not callable(decompose_fn):
        return {tok}

    tags = [t.strip() for t in cpos_token.split("+") if t.strip() and t.strip() != "NULL"]
    n = min(len(morph_parts), len(tags))
    if n < 2:
        return {tok}

    seeds: Set[str] = {tok}
    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    for i in range(n - 1):
        left = morph_parts[i]
        right = morph_parts[i + 1]
        if not left or right not in {"아", "어"}:
            continue
        if tags[i] not in pred_tags or tags[i + 1] not in ENDING_TAGS:
            continue
        # Avoid interfering with 하다/여 계열; those are handled by separate labels.
        if left.endswith("하"):
            continue
        l_cho, l_jung, l_jong = decompose_fn(left[-1])
        if not l_cho or l_jong != " ":
            continue
        if (right == "아" and l_jung != "ㅏ") or (right == "어" and l_jung != "ㅓ"):
            continue

        raw = _call(check_jaum_token, left + right)
        good = left
        for cur in list(seeds):
            if raw in cur:
                seeds.add(cur.replace(raw, good, 1))
    return seeds


def _generate_i_drop_variants_from_parts(
    cmor_token: str,
    cpos_token: str,
    strict_i_drop: bool,
) -> Set[str]:
    """
    Build copula-이 keep/drop variants directly from morpheme sequence.
    This captures forms like:
      마찬가지+이+ㄴ -> 마찬가지인 / 마찬가진
      혼자+이+기 -> 혼자이기 / 혼자기
      언제+이+ㄴ가 -> 언제인가 / 언젠가
      안식처+이+ㅂ니다 -> 안식처입니다 / 안식첩니다
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    if n < 3:
        tok = merged_token_from_cmor(cmor_token)
        forms = {tok} if tok else set()
        if n >= 2 and parts[0] == "이" and tags[0] in {"VCP", "VCN"} and parts[1].startswith(("라는", "란", "라")):
            dropped = _call(check_jaum_token, parts[1])
            if dropped:
                forms.add(dropped)
        return forms

    eligible_i_positions: List[int] = []
    for i in range(n - 2):
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] not in ENDING_TAGS:
            continue
        eligible_i_positions.append(i + 1)

    base = tuple(parts[:n])
    if not eligible_i_positions:
        tok = merged_token_from_cmor(cmor_token)
        return {tok} if tok else set()

    variants: Set[str] = set()
    # Enumerate keep/drop subsets over eligible copula-이 positions.
    k = len(eligible_i_positions)
    masks = range(1 << k)
    if strict_i_drop:
        # Strict: require drop for all eligible copula-이 positions.
        masks = [((1 << k) - 1)]
    for mask in masks:
        drop_idx = set()
        for bit in range(k):
            if (mask >> bit) & 1:
                drop_idx.add(eligible_i_positions[bit])
        kept = [p for idx, p in enumerate(base) if idx not in drop_idx]
        if not kept:
            continue
        tok = "".join(kept)
        tok = check_jaum_token(tok)
        if tok:
            variants.add(tok)
    return variants


def _generate_geot_ilkka_ra_allowed(cmor_token: str, cpos_token: str) -> Set[str]:
    """
    Special-case allowed set for:
      것+이+ㄹ까+이+라...
    Valid answers are only:
      - 것일까라는 (drop second 이)
      - 걸까라는   (것 준말 + drop second 이)
    Excludes: 것일까이라는
    """
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    n = min(len(parts), len(tags))
    out: Set[str] = set()
    if n < 5:
        return out

    for i in range(n - 4):
        if parts[i] != "것" or tags[i] != "NNB":
            continue
        if parts[i + 1] != "이" or tags[i + 1] != "VCP":
            continue
        if tags[i + 2] not in ENDING_TAGS or not parts[i + 2].startswith("ㄹ까"):
            continue
        if parts[i + 3] != "이" or tags[i + 3] != "VCP":
            continue
        if tags[i + 4] not in ENDING_TAGS or not parts[i + 4].startswith("라"):
            continue

        prefix = parts[:i]
        suffix = parts[i + 5 : n]

        # Keep first 이, drop second 이 -> 것일까라는...
        keep_first_drop_second = prefix + [parts[i], parts[i + 1], parts[i + 2], parts[i + 4]] + suffix
        tok1 = _call(check_jaum_token, "".join(keep_first_drop_second))
        if tok1:
            out.add(tok1)

        # 것 준말 + drop second 이 -> 걸까라는...
        tail = parts[i + 2]
        geot_short = "걸" + tail[1:] if tail.startswith("ㄹ") else "걸" + tail
        geot_short_drop_second = prefix + [geot_short, parts[i + 4]] + suffix
        tok2 = _call(check_jaum_token, "".join(geot_short_drop_second))
        if tok2:
            out.add(tok2)
        break

    return out


def _apply_label_rule_once(
    label: str,
    tok: str,
    cpos_token: str,
    morph_parts: List[str],
    strict_i_drop: bool,
) -> str:
    if not tok:
        return tok

    if label == "반모음화":
        tok = _call_rule(tok, cpos_token, morph_parts, "rule_semivowel_contraction_with_context", "rule_semivowel_contraction")
        tok = _apply_copula_i_semivowel_contraction(tok)
        return tok

    if label == "여 불규칙":
        return _apply_hayeo_contraction(_apply_yeo_irregular_full(tok))

    if label == "하다 축약":
        tok = _call_rule(tok, cpos_token, morph_parts, "rule_ha_eo_contraction_with_context", "rule_ha_eo_contraction")
        tok = _call_rule(tok, cpos_token, morph_parts, "rule_ha_aya_aux_collapse")
        tok = _call_rule(tok, cpos_token, morph_parts, "rule_ha_omission_after_aya_before_get")
        return tok

    if label == "시어요 축약":
        return _call_rule(tok, cpos_token, morph_parts, "rule_si_eoyo_to_seyo_with_context", "rule_si_eoyo_to_seyo")

    if label == "되어 준말":
        return _call_rule(tok, cpos_token, morph_parts, "rule_semivowel_contraction_with_context", "rule_semivowel_contraction")

    if label == "나/저/너+의 준말":
        return _call_rule(tok, cpos_token, morph_parts, "rule_np_eui_short_with_context")

    if label == "그것이 준말":
        return tok.replace("그것이", "그게")

    if label == "나/너에게 준말":
        return tok.replace("나에게", "내게").replace("너에게", "네게")

    if label == "무엇+이+ㄴ가 준말":
        return tok.replace("무엇인가", "무언가")

    if label == "자기의 준말":
        return tok.replace("자기의", "제")

    if label == "원하지 준말":
        return tok.replace("원하지", "원치")

    if label == "무엇+ㄹ 축약":
        return _call_rule(tok, cpos_token, morph_parts, "rule_mueot_r_short_with_context")

    if label == "것+이 준말":
        return _call_rule(tok, cpos_token, morph_parts, "rule_geot_i_short_with_context")

    if label == "것 준말":
        return _call_rule(tok, cpos_token, morph_parts, "rule_geot_short_with_context")

    if label == "ㅣ 탈락":
        if strict_i_drop:
            return _apply_i_drop_rule(tok, cpos_token, morph_parts)
        return _apply_i_drop_rule(tok, cpos_token, morph_parts)

    return tok


_SAME_VOWEL = {("ㅏ", "ㅏ"), ("ㅓ", "ㅓ"), ("ㅕ", "ㅓ")}


def _apply_same_vowel_deletion(tok: str, cpos_token: str, morph_parts: List[str]) -> str:
    """Delete an ending's 아/어 into a same-vowel stem: 나+았 -> 났, 서+어 -> 서.

    The deletion is obligatory (맞춤법 제34항), so unlike the optional
    contractions it applies to the canonical seed itself, whatever the labels.
    하 takes the 여 irregular instead, and a registered compound keeps its
    vowel (자아내다).
    """
    tags = split_tags(cpos_token)
    n = min(len(morph_parts), len(tags))
    for i in range(n - 1):
        left, right = morph_parts[i], morph_parts[i + 1]
        if not left or not right or left.endswith("하"):
            continue
        if tags[i] not in {"VV", "VA", "VX", "XSV", "XSA"} or tags[i + 1] not in ENDING_TAGS:
            continue
        if _rules._is_preserved_compound(morph_parts, tags, i):
            continue
        l_cho, l_jung, l_jong = decompose(left[-1])
        r_cho, r_jung, r_jong = decompose(right[0])
        if not l_cho or l_jong != " " or r_cho != "ㅇ" or (l_jung, r_jung) not in _SAME_VOWEL:
            continue
        raw = _call(check_jaum_token, left + right)
        good = left[:-1] + compose(l_cho, l_jung, r_jong) + right[1:]
        if raw and raw in tok:
            tok = tok.replace(raw, good, 1)
    return tok


def _build_canonical_surface(
    cmor_token: str,
    cpos_token: str,
    labels: List[str],
    strict_i_drop: bool,
) -> str:
    parts = split_morph_parts(cmor_token)
    tok = merged_token_from_cmor(cmor_token)

    # Mandatory prerequisite normalizations based on detected rule labels.
    if "ㄷ 불규칙" in labels:
        tok = _call_rule(tok, cpos_token, parts, "rule_d_irregular")
    if "ㅅ 불규칙" in labels:
        tok = _call_rule(tok, cpos_token, parts, "rule_s_irregular")
    if "ㅂ 불규칙" in labels:
        tok = _call_rule(tok, cpos_token, parts, "rule_b_irregular")
    if "르 불규칙" in labels:
        tok = _call_rule(tok, cpos_token, parts, "rule_reu_irregular")
    if "ㅜ 불규칙" in labels:
        tok = _call_rule(tok, cpos_token, parts, "rule_u_irregular_pu")
    if "ㅡ 규칙 활용" in labels:
        tok = _call_rule(tok, cpos_token, parts, "rule_eu_drop")
        tok = _call_rule(tok, cpos_token, parts, "rule_drop_aeo_before_nika_myeon")
    tok = _apply_same_vowel_deletion(tok, cpos_token, parts)

    # Multi labels that should be normalized before optional alternatives.
    if "시어요 축약" in labels:
        tok = _apply_label_rule_once("시어요 축약", tok, cpos_token, parts, strict_i_drop)
    if "하다 축약" in labels:
        tok = _apply_label_rule_once("하다 축약", tok, cpos_token, parts, strict_i_drop)
    if strict_i_drop and "ㅣ 탈락" in labels:
        tok = _apply_label_rule_once("ㅣ 탈락", tok, cpos_token, parts, strict_i_drop)

    return tok


def _eo_drop_forms(cmor_token: str, cpos_token: str) -> Set[str]:
    parts = split_morph_parts(cmor_token)
    tags = split_tags(cpos_token)
    forms: Set[str] = set()
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] not in {"VV", "VA", "VX", "XSV", "XSA"}:
            continue
        if tags[i + 1] not in ENDING_TAGS:
            continue
        if not parts[i].endswith(("내", "네", "대", "데")):
            continue
        if not parts[i + 1].startswith(("어야", "어서", "어요", "어도")):
            continue
        prefix = "".join(parts[:i])
        suffix = parts[i + 1][1:] + "".join(parts[i + 2:])
        expanded = "".join(parts)
        contracted = prefix + parts[i] + suffix
        forms.add(expanded)
        forms.add(contracted)
    return forms


def _allowed_forms_for_label(
    label: str,
    gold_token: str,
    cmor_token: str,
    cpos_token: str,
    strict_i_drop: bool,
    labels: List[str],
) -> Set[str]:
    if not gold_token:
        return set()
    if label == "하다 축약" and "여 불규칙" in labels:
        return set()
    parts = split_morph_parts(cmor_token)
    if _is_geot_ilkka_i_ra_series(cmor_token, cpos_token) and label in {"것 준말", "ㅣ 탈락"}:
        return _generate_geot_ilkka_ra_allowed(cmor_token, cpos_token)

    canonical = _build_canonical_surface(cmor_token, cpos_token, labels, strict_i_drop)
    forms: Set[str] = set()
    if canonical:
        forms.add(canonical)

    if label == "시어요 축약":
        tags = split_tags(cpos_token)
        n = min(len(parts), len(tags))
        forms = set()
        for i in range(n - 1):
            if parts[i] == "시" and parts[i + 1].startswith("어요"):
                prefix = "".join(parts[:i])
                suffix = parts[i + 1][2:] + "".join(parts[i + 2:])
                if prefix.endswith("말"):
                    prefix = prefix[:-1] + "마"
                forms.add(prefix + "셔요" + suffix)
                forms.add(prefix + "세요" + suffix)
    elif label == "나/저/너+의 준말":
        tags = split_tags(cpos_token)
        n = min(len(parts), len(tags))
        shorts = {"나": "내", "저": "제", "너": "네"}
        for i in range(n - 1):
            if tags[i] == "NP" and tags[i + 1] == "JKG" and parts[i] in shorts and parts[i + 1] == "의":
                forms.add(parts[i] + "의")
                forms.add(shorts[parts[i]])
    elif label == "나/너에게 준말":
        tags = split_tags(cpos_token)
        n = min(len(parts), len(tags))
        shorts = {"나": "내", "너": "네"}
        for i in range(n - 1):
            if tags[i] == "NP" and tags[i + 1] == "JKB" and parts[i] in shorts and parts[i + 1] == "에게":
                expanded = parts[i] + "에게"
                short = shorts[parts[i]] + "게"
                forms.add(expanded)
                forms.add(short)
    elif label == "무엇+이+ㄴ가 준말":
        raw = merged_token_from_cmor(cmor_token)
        if "무엇인가" in raw:
            forms.add(raw)
            forms.add(raw.replace("무엇인가", "무언가", 1))
    elif label == "무엇+ㄹ 축약":
        tags = split_tags(cpos_token)
        n = min(len(parts), len(tags))
        for i in range(n - 1):
            if parts[i] == "무엇" and parts[i + 1] in {"ㄹ", "을"} and tags[i] == "NP" and tags[i + 1] == "JKO":
                forms.add("무엇을")
                forms.add("무얼")
                forms.add("뭘")
    elif label == "말아 준말":
        raw = merged_token_from_cmor(cmor_token)
        is_prohibitive = _is_prohibitive_mal_a(cmor_token, cpos_token)
        if "말아" in raw:
            forms.add(raw)
            if is_prohibitive:
                forms.add(raw.replace("말아", "마", 1))
                forms.add(raw.replace("말아", "마라", 1))
        if is_prohibitive and "마" in gold_token:
            forms.add(gold_token.replace("마", "말아", 1))
            forms.add(gold_token.replace("마", "마라", 1))
    elif label == "어 탈락":
        forms = _eo_drop_forms(cmor_token, cpos_token)
    elif label == "여 불규칙":
        raw = merged_token_from_cmor(cmor_token)
        full = _apply_yeo_irregular_full(raw)
        # Keep only normalized full/short variants for this label.
        forms = set()
        if full:
            forms.add(full)
            forms.add(_apply_hayeo_contraction(full))
    elif label == "것 준말":
        tags = split_tags(cpos_token)
        n = min(len(parts), len(tags))
        for i in range(n - 3):
            if (
                parts[i] == "것"
                and tags[i] == "NNB"
                and parts[i + 1] == "이"
                and tags[i + 1] in {"VCP", "VCN"}
                and parts[i + 2].startswith(("ㄴ가", "는가"))
                and tags[i + 2] in ENDING_TAGS
                and parts[i + 3].startswith("에")
                and tags[i + 3] == "JKB"
            ):
                short = _call(check_jaum_token, "거" + parts[i + 2] + parts[i + 3])
                if short:
                    forms.add(short)
    if label == "ㅣ 탈락":
        forms.update(_generate_i_drop_variants_from_parts(cmor_token, cpos_token, strict_i_drop))
    elif label == "반모음화":
        seed_forms = _generate_pre_semivowel_seed_variants(canonical, cpos_token, parts)
        for seed in seed_forms:
            forms.update(_generate_semivowel_variants(seed, cpos_token, parts))
        tags = split_tags(cpos_token)
        n = min(len(parts), len(tags))
        for i in range(n - 1):
            if parts[i] == "아니" and parts[i + 1].startswith("에요"):
                expanded = _call(check_jaum_token, parts[i] + parts[i + 1])
                contracted = "아녜요" + parts[i + 1][2:]
                for form in list(forms) or [canonical]:
                    if expanded and expanded in form:
                        forms.add(form.replace(expanded, contracted, 1))
                if expanded:
                    forms.add(expanded)
                forms.add(contracted)
    elif label != "시어요 축약":
        primary = _apply_label_rule_once(label, canonical, cpos_token, parts, strict_i_drop)
        if primary:
            forms.add(primary)

    # Allow one extra composition pass with other detected multi labels.
    for other in labels:
        if other == label or other not in MULTI_ANSWER_RULE_LABELS:
            continue
        cur = list(forms)
        for f in cur:
            nxt = _apply_label_rule_once(other, f, cpos_token, parts, strict_i_drop)
            if nxt:
                forms.add(nxt)

    # 무엇+ㄹ/을 can surface as the full form or contracted forms.
    if label == "무엇+ㄹ 축약":
        forms = {f for f in forms if f in {"무엇을", "무얼", "뭘"}}

    # If the eojeol is a 하+아/어 여-irregular candidate, raw joined forms
    # like 하아/하았 are intermediate strings, not valid accepted surfaces.
    if "여 불규칙" in labels or "하다 축약" in labels:
        forms = {_normalize_hayeo_surface_candidate(f) for f in forms if f}

    # Always include gold itself only when it is produced by rule pipeline.
    # (Fail-closed: do not auto-whitelist unseen forms.)
    return forms


def merged_token_from_cmor(cmor_token: str) -> str:
    parts = split_morph_parts(cmor_token)
    if not parts:
        return ""
    tok = "".join(parts)
    try:
        tok = check_jaum_token(tok)
    except Exception:
        pass
    return tok


SEMANTIC_DEPENDENT_LEMMAS = {"걷", "곱", "굽", "누르", "닫", "되묻", "묻", "이르", "치걷", "파묻"}


PREDICATE_TAGS = {"VV", "VA", "VX", "XSV", "XSA"}


H_SHORT_SPECIAL_STEMS = {
    "그러": "그렇",
    "이러": "이렇",
    "저러": "저렇",
    "어떠": "어떻",
    "아무러": "아무렇",
}


VOICELESS_JONGS = {"ㄱ", "ㄷ", "ㅂ", "ㅅ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㄲ", "ㅆ"}


def strict_labels_for_eojeol(labels: Sequence[str], cmor_tok: str, cpos_tok: str) -> List[str]:
    strict: List[str] = []
    if "ㅣ 탈락" in labels and _is_strict_i_drop_case(cmor_tok, cpos_tok):
        strict.append("ㅣ 탈락")
    if "하다 축약" in labels and _is_strict_ha_contraction_case(cmor_tok, cpos_tok):
        strict.append("하다 축약")
    if "반모음화" in labels and _is_strict_semivowel_case(cmor_tok, cpos_tok):
        strict.append("반모음화")
    if "것 준말" in labels and _is_strict_geot_short_case(cmor_tok, cpos_tok):
        strict.append("것 준말")
    return strict


def stem_has_voiceless_final(stem: str) -> bool:
    decompose = getattr(_rules, "decompose", None)
    if not callable(decompose):
        return False
    for ch in reversed(stem):
        if not (len(ch) == 1 and 0xAC00 <= ord(ch) <= 0xD7A3):
            continue
        try:
            _cho, _jung, jong = decompose(ch)
        except Exception:
            return False
        return jong in VOICELESS_JONGS
    return False


def is_prohibitive_mal_a(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] == "말" and parts[i + 1] == "아" and tags[i] == "VX" and tags[i + 1] == "EF":
            return True
    return False


SEMANTIC_SURFACE_PREFIXES = {
    "걷": {"걷어": ("걸어",), "걷으": ("걸으",), "걷을": ("걸을",)},
    "묻": {"묻어": ("물어",), "묻으": ("물으",), "묻을": ("물을",)},
    "닫": {"닫아": ("달아",), "닫으": ("달으",), "닫을": ("달을",)},
    "곱": {"곱아": ("고와",), "곱어": ("고워",), "곱으": ("고우",), "곱을": ("고울",)},
    # 굽+ㄴ/ㄹ은 매개모음 없이 자모가 어간 종성으로 결합해 `군`/`굴`로 병합된다.
    "굽": {"굽어": ("구워",), "굽으": ("구우",), "굽을": ("구울",), "군": ("구운",), "굴": ("구울",)},
    "누르": {"누르어": ("눌러",), "누르으": ("누르",), "누르을": ("누를",)},
    "이르": {"이르어": ("이르러", "일러"), "이르으": ("이르",), "이르을": ("이를",)},
}


def semantic_surface_replacements(cmor_tok: str, cpos_tok: str, gold: str) -> List[Tuple[str, str]]:
    parts = split_morph_parts(cmor_tok)
    tags = split_tags(cpos_tok)
    n = min(len(parts), len(tags))
    replacements: List[Tuple[str, str]] = []
    for i in range(n - 1):
        if tags[i] not in PREDICATE_TAGS or parts[i] not in SEMANTIC_DEPENDENT_LEMMAS:
            continue
        raw = check_jaum_token(parts[i] + parts[i + 1])
        if not raw:
            continue
        for raw_prefix, candidates in SEMANTIC_SURFACE_PREFIXES.get(parts[i], {}).items():
            if not raw.startswith(raw_prefix):
                continue
            for candidate in candidates:
                if candidate in gold:
                    replacements.append((raw_prefix, candidate))
                    break
            break
    return replacements


def preserve_semantic_gold_surface(forms: Set[str], info: EojeolInfo) -> Set[str]:
    if not info.semantic_lemmas:
        return forms
    replacements = semantic_surface_replacements(info.cmor_tok, info.cpos_tok, info.gold)
    if not replacements:
        return forms
    out: Set[str] = set()
    for form in forms:
        fixed = form
        for raw, target in replacements:
            fixed = fixed.replace(raw, target)
        out.add(fixed)
    return out


def ha_short_forms(cmor_tok: str, cpos_tok: str, gold: str) -> Set[str]:
    with redirect_stdout(io.StringIO()):
        expanded = merged_token_from_cmor(cmor_tok)
    forms = {form for form in (expanded, gold) if form}
    parts = split_morph_parts(cmor_tok)
    tags = split_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] not in {"VV", "VA", "XSV", "XSA"}:
            continue
        # 하 as its own morpheme (원+하+지) or as the stem's tail (원하+지).
        if parts[i] == "하" and i >= 1:
            prev = parts[i - 1]
        elif parts[i].endswith("하") and len(parts[i]) >= 2:
            prev = parts[i][:-1]
        else:
            continue
        ending = parts[i + 1]
        if not prev or not ending:
            continue
        if ending.startswith("게"):
            if prev in H_SHORT_SPECIAL_STEMS:
                forms.add(expanded.replace(prev + "하게", H_SHORT_SPECIAL_STEMS[prev] + "게", 1))
            elif stem_has_voiceless_final(prev):
                forms.add(expanded.replace(prev + "하게", prev + "게", 1))
            else:
                forms.add(expanded.replace(prev + "하게", prev + "케", 1))
        elif ending.startswith("도록"):
            short = "도록" if stem_has_voiceless_final(prev) else "토록"
            forms.add(expanded.replace(prev + "하도록", prev + short, 1))
        elif ending.startswith("다가"):
            short = "다가" if stem_has_voiceless_final(prev) else "타가"
            forms.add(expanded.replace(prev + "하다가", prev + short, 1))
        elif ending.startswith("지"):
            short = "지" if stem_has_voiceless_final(prev) else "치"
            forms.add(expanded.replace(prev + "하지", prev + short, 1))
    return {form for form in forms if form}


def semantic_lemmas_for_eojeol(cmor_tok: str, cpos_tok: str) -> List[str]:
    parts = split_morph_parts(cmor_tok)
    tags = split_tags(cpos_tok)
    lemmas: List[str] = []
    for part, tag in zip(parts, tags):
        if tag in PREDICATE_TAGS and part in SEMANTIC_DEPENDENT_LEMMAS and part not in lemmas:
            lemmas.append(part)
    return lemmas


def allowed_forms_for_info(info: EojeolInfo) -> List[str]:
    if not info.non_strict_labels:
        # A registered 본말/준말 compound alternates on its own, with no other
        # label needed. Without this, 내+어+놓+았+다 keeps its pair only because
        # 반모음화 happens to apply, while 내+어+놓+는 loses 내어놓는.
        pair = _bonmal_pair(info)
        if len(pair) > 1 and info.gold in pair:
            return sorted(pair)
        # A morpheme-pair contraction needs no label either, and 것+으로 rows
        # carry none: the corpus tags 춥+었+던+것+으로 as ㅂ 불규칙. Seed from the
        # engine's realization so the ㅂ-irregular stem is already resolved,
        # then let the contraction apply.
        seeded = _expand_variants({info.gold}, info)
        if len(seeded) > 1 and info.gold in seeded:
            return sorted(seeded)
        return [info.gold] if info.gold else []
    forms: Set[str] = set()
    for label in info.non_strict_labels:
        if label == "하다 축약" and "여 불규칙" in info.rules:
            continue
        if label == "터이다 축약":
            with redirect_stdout(io.StringIO()):
                expanded = merged_token_from_cmor(info.cmor_tok)
                short = _call_rule(
                    expanded,
                    info.cpos_tok,
                    split_morph_parts(info.cmor_tok),
                    "rule_teo_ida_short_with_context",
                )
            forms.update(form for form in (expanded, short) if form)
            continue
        if label == "나/저/너+의 준말":
            pronoun_shorts = {"나": "내", "저": "제", "너": "네"}
            parts = split_morph_parts(info.cmor_tok)
            tags = split_tags(info.cpos_tok)
            for i in range(min(len(parts), len(tags)) - 1):
                if tags[i] == "NP" and tags[i + 1] == "JKG" and parts[i] in pronoun_shorts and parts[i + 1] == "의":
                    expanded = parts[i] + "의"
                    short = pronoun_shorts[parts[i]]
                    forms.add(info.gold)
                    if expanded in info.gold:
                        forms.add(info.gold.replace(expanded, short, 1))
                    if short in info.gold:
                        forms.add(info.gold.replace(short, expanded, 1))
            continue
        if label == "나/너에게 준말":
            pronoun_shorts = {"나": "내", "너": "네"}
            parts = split_morph_parts(info.cmor_tok)
            tags = split_tags(info.cpos_tok)
            for i in range(min(len(parts), len(tags)) - 1):
                if tags[i] == "NP" and tags[i + 1] == "JKB" and parts[i] in pronoun_shorts and parts[i + 1] == "에게":
                    expanded = parts[i] + "에게"
                    short = pronoun_shorts[parts[i]] + "게"
                    forms.add(info.gold)
                    if expanded in info.gold:
                        forms.add(info.gold.replace(expanded, short, 1))
                    if short in info.gold:
                        forms.add(info.gold.replace(short, expanded, 1))
            continue
        if label == "누구+가 준말":
            parts = split_morph_parts(info.cmor_tok)
            tags = split_tags(info.cpos_tok)
            forms.add(info.gold)
            for i in range(min(len(parts), len(tags)) - 1):
                if parts[i] == "누구" and parts[i + 1] == "가" and tags[i] == "NP" and tags[i + 1] in {"JKS", "JKC"}:
                    expanded = "누구가"
                    short = "누가"
                    if expanded in info.gold:
                        forms.add(info.gold.replace(expanded, short, 1))
                    if short in info.gold:
                        forms.add(info.gold.replace(short, expanded, 1))
            continue
        if label == "무엇+이+ㄴ가 준말":
            with redirect_stdout(io.StringIO()):
                expanded = merged_token_from_cmor(info.cmor_tok)
            forms.add(info.gold)
            if "무엇인가" in expanded:
                forms.add(expanded)
                forms.add(expanded.replace("무엇인가", "무언가", 1))
            if "무언가" in info.gold:
                forms.add(info.gold.replace("무언가", "무엇인가", 1))
            continue
        if label == "무엇+ㄹ 축약":
            parts = split_morph_parts(info.cmor_tok)
            tags = split_tags(info.cpos_tok)
            forms.add(info.gold)
            for i in range(min(len(parts), len(tags)) - 1):
                if parts[i] == "무엇" and parts[i + 1] in {"ㄹ", "을"} and tags[i] == "NP" and tags[i + 1] == "JKO":
                    forms.update({"무엇을", "무얼", "뭘"})
            continue
        if label == "것+이 준말":
            parts = split_morph_parts(info.cmor_tok)
            tags = split_tags(info.cpos_tok)
            forms.add(info.gold)
            for i in range(min(len(parts), len(tags)) - 1):
                if parts[i] == "것" and parts[i + 1] == "이" and tags[i] == "NNB" and tags[i + 1] in {"JKS", "JKC"}:
                    expanded = parts[i] + parts[i + 1]
                    forms.add(expanded)
                    forms.add("게")
                    if expanded in info.gold:
                        forms.add(info.gold.replace(expanded, "게", 1))
                    if "게" in info.gold:
                        forms.add(info.gold.replace("게", expanded, 1))
            continue
        if label == "시어요 축약":
            parts = split_morph_parts(info.cmor_tok)
            tags = split_tags(info.cpos_tok)
            for i in range(min(len(parts), len(tags)) - 1):
                if parts[i] == "시" and parts[i + 1].startswith("어요"):
                    prefix = "".join(parts[:i])
                    suffix = parts[i + 1][2:] + "".join(parts[i + 2:])
                    if prefix.endswith("말"):
                        prefix = prefix[:-1] + "마"
                    forms.add(prefix + "셔요" + suffix)
                    forms.add(prefix + "세요" + suffix)
            continue
        if label == "하 준말":
            forms.update(ha_short_forms(info.cmor_tok, info.cpos_tok, info.gold))
            continue
        if label == "말아 준말":
            with redirect_stdout(io.StringIO()):
                expanded = merged_token_from_cmor(info.cmor_tok)
            forms.add(info.gold)
            if "말아" in expanded:
                forms.add(expanded)
                if is_prohibitive_mal_a(info.cmor_tok, info.cpos_tok):
                    forms.add(expanded.replace("말아", "마", 1))
                    forms.add(expanded.replace("말아", "마라", 1))
            if is_prohibitive_mal_a(info.cmor_tok, info.cpos_tok) and "마" in info.gold:
                forms.add(info.gold.replace("마", "말아", 1))
                forms.add(info.gold.replace("마", "마라", 1))
            continue
        if label == "어 탈락":
            with redirect_stdout(io.StringIO()):
                forms.update(_eo_drop_forms(info.cmor_tok, info.cpos_tok))
                forms.update(_bonmal_pair(info))
            continue
        with redirect_stdout(io.StringIO()):
            forms.update(
                _allowed_forms_for_label(
                    label,
                    info.gold,
                    info.cmor_tok,
                    info.cpos_tok,
                    _is_strict_i_drop_case(info.cmor_tok, info.cpos_tok),
                    info.rules,
                )
            )
    # The anchor is a legal realization by construction (engine output, or the
    # observed gold), so it always seeds the variant composition. Without it a
    # label handler that does not re-emit the anchor — the copula ㅣ-drop rules
    # applied to a non-copula ㅣ-drop like 재미있->재밌 — leaves nothing for the
    # stem-swap and 어-drop relations to build on.
    if info.gold:
        forms.add(info.gold)
    forms = _expand_variants(forms, info)
    forms = preserve_semantic_gold_surface(forms, info)
    if "여 불규칙" in info.rules or "하다 축약" in info.rules:
        normalize_yeo = globals().get("_normalize_hayeo_surface_candidate")
        if callable(normalize_yeo):
            forms = {normalize_yeo(form) for form in forms if form}
    if info.gold in forms:
        return sorted(forms)
    return [info.gold] if info.gold else []

@dataclass(frozen=True)
class EojeolInfo:
    """What the generator needs about one eojeol.

    `gold` is the anchor: the observed surface when the benchmark calls in, the
    engine's own realization when the library does.
    """

    gold: str
    cmor_tok: str
    cpos_tok: str
    rules: Sequence[str] = ()
    strict_labels: Sequence[str] = ()
    non_strict_labels: Sequence[str] = ()
    semantic_lemmas: Sequence[str] = ()
    eojeol_idx: int = 0


def _morphemes_of(info: "EojeolInfo"):
    from .types import Morpheme

    parts = split_morph_parts(info.cmor_tok)
    tags = split_tags(info.cpos_tok)
    return tuple(Morpheme(p, t) for p, t in zip(parts, tags))


def _expand_variants(forms: Set[str], info: "EojeolInfo") -> Set[str]:
    from . import variants

    return variants.expand(set(forms), _morphemes_of(info))


def _bonmal_pair(info: "EojeolInfo") -> Set[str]:
    from . import variants

    return variants.bonmal_pair(_morphemes_of(info))


def info_for(morphemes: Sequence, anchor: str, labels: Sequence[str] | None = None) -> EojeolInfo:
    """Build the carrier from a morpheme sequence and an anchor surface."""
    from . import labeling

    parts = [m.form for m in morphemes if m.form and m.form not in CONTROL_MORPHS]
    tags = [m.pos for m in morphemes if m.form and m.form not in CONTROL_MORPHS]
    cmor, cpos = "+".join(parts), "+".join(tags)
    if labels is None:
        labels = labeling.labels_for(cmor, cpos, anchor)
    strict = strict_labels_for_eojeol(labels, cmor, cpos)
    non_strict = [l for l in labels if l in MULTI_ANSWER_RULE_LABELS and l not in strict]
    return EojeolInfo(
        gold=anchor,
        cmor_tok=cmor,
        cpos_tok=cpos,
        rules=list(labels),
        strict_labels=strict,
        non_strict_labels=non_strict,
        semantic_lemmas=semantic_lemmas_for_eojeol(cmor, cpos),
    )


def forms_for(morphemes: Sequence, anchor: str, labels: Sequence[str] | None = None) -> Set[str]:
    """Accepted realizations of `morphemes`, anchored on `anchor`."""
    return set(allowed_forms_for_info(info_for(morphemes, anchor, labels)))
