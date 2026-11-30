"""Which alternations a morpheme sequence is subject to.

Each eojeol is labeled by comparing its morpheme string against a surface: pass
the observed gold to reproduce the corpus's labels, or the engine's own
realization when there is no gold.
"""

from __future__ import annotations

import re

from typing import Dict, List, Sequence, Set

from .rules import realize as _rules
from .rules.jamo import decompose


def split_morph_parts(cmor_tok: str) -> List[str]:
    return [part for part in cmor_tok.split("+") if part and part not in {"ADD", "NULL"}]


def split_pos_tags(cpos_tok: str) -> List[str]:
    return [tag for tag in cpos_tok.split("+") if tag and tag != "NULL"]


def split_rules(text: str) -> List[str]:
    if not text or text == "미분류":
        return []
    return [label.strip() for label in text.split("|") if label.strip()]



IDIOM_MARKERS = {
    "달디",
    "잘디",
    "멀지않",
    "말지못",
    "말아",
    "가늘다랗",
    "멀다랗",
    "가물",
    "알은척",
    "알은체",
}


RULE_DISPLAY = {
    "l_idiom": "ㄹ 특수 용례",
    "l_drop": "ㄹ 탈락",
    "i_drop": "ㅣ 탈락",
    "d_irregular": "ㄷ 불규칙",
    "s_irregular": "ㅅ 불규칙",
    "b_irregular": "ㅂ 불규칙",
    "h_irregular": "ㅎ 불규칙",
    "h_drop": "ㅎ 탈락",
    "reu_irregular": "르 불규칙",
    "u_irregular_pu": "ㅜ 불규칙",
    "eu_drop": "ㅡ 규칙 활용",
    "ss_yo_to_eoyo": "ㅆ요 보정",
    "si_eoyo_to_seyo": "시어요 축약",
    "np_eui_short": "나/저+의 준말",
    "nugu_ga_short": "누구+가 준말",
    "geugeos_i_short": "그것이 준말",
    "na_ege_short": "나/너에게 준말",
    "mueot_inga_short": "무엇+이+ㄴ가 준말",
    "jagi_eui_short": "자기의 준말",
    "waenyahamyeon_short": "왜냐하면 준말",
    "mueot_r_short": "무엇+ㄹ 축약",
    "wonhaji_short": "원하지 준말",
    "geot_i_short": "것+이 준말",
    "geot_short": "것 준말",
    "teo_ida_short": "터이다 축약",
    "yeo_irregular": "여 불규칙",
    "ha_eo_contraction": "하다 축약",
    "ae_irregular": "애 불규칙",
    "doeeo_short": "되어 준말",
    "semivowel_contraction": "반모음화",
    "sait_siot": "사이시옷",
}


def _set_attr(module, name: str) -> Set[str]:
    val = getattr(module, name, None)
    if val is None:
        return set()
    if isinstance(val, (set, list, tuple)):
        return {str(v) for v in val}
    return set()


def build_rule_map(mine_module) -> Dict[str, Set[str]]:
    d_set = _set_attr(mine_module, "D_IRREGULAR_STEMS")
    s_set = _set_attr(mine_module, "S_IRREGULAR_STEMS")
    b_u_set = _set_attr(mine_module, "B_IRREGULAR_U_STEMS")
    b_o_set = _set_attr(mine_module, "B_IRREGULAR_O_STEMS")
    h_set = _set_attr(mine_module, "H_IRREGULAR_STEMS")
    reu_set = _set_attr(mine_module, "REU_IRREGULAR_STEMS")
    pu_set = {"푸"}

    return {
        "l_idiom": set(IDIOM_MARKERS),
        "d_irregular": d_set,
        "s_irregular": s_set,
        "b_irregular": b_u_set | b_o_set,
        "h_irregular": h_set,
        "reu_irregular": reu_set,
        "u_irregular_pu": pu_set,
    }


def _is_l_drop_candidate(cmor: str, cpos: str, decompose_fn) -> bool:
    """
    Detect ㄹ 탈락 candidates from morpheme/POS shape.
    Scan internal morpheme boundaries so forms like '앞+에+살+는',
    '알+으+ㄴ다' are also detected.
    """
    if decompose_fn is None:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not tags:
            continue

        has_pred = any(t in pred_tags for t in tags)
        has_end = any(t in ending_tags for t in tags)
        if not (has_pred and has_end):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            l_cho, _, l_jong = decompose_fn(left[-1])
            if not l_cho or l_jong != "ㄹ":
                continue

            # If per-morpheme tags align, require local predicate at left.
            if j < len(tags) and tags[j] not in pred_tags:
                continue

            # Core ㄹ-drop ending patterns.
            if right.startswith(("느", "는", "ㄴ", "은", "니", "냐", "네", "나", "ㅂ", "ㅅ", "오", "세", "시")):
                return True

            # (으)-group endings (e.g., 알+으+ㄴ다, 살+으+니까, 만들+으+세요)
            if right == "으" and j + 2 < len(parts):
                third = parts[j + 2]
                if j + 2 < len(tags) and tags[j + 2] in ending_tags:
                    return True
                if third.startswith(("ㄴ", "ㅂ", "니", "세", "시", "면", "오")):
                    return True

    return False


def _is_predicate_like_tags(tags: List[str]) -> bool:
    pred_tags = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM"}
    return any(t in pred_tags for t in tags) and any(t in ending_tags for t in tags)


def _is_eu_drop_candidate(cmor: str, cpos: str, decompose_fn, reu_stems: Set[str]) -> bool:
    """
    Detect ㅡ 규칙 활용 candidates from morpheme/POS shape.
    Example: 바쁘+아요 (VA+EF) -> 바빠요
    """
    if decompose_fn is None:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue

            # Prefer local POS alignment when available.
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue

            # If this boundary is a registered 르-irregular stem context,
            # keep label priority on 르 불규칙 instead of ㅡ 규칙 활용.
            if any(left.endswith(stem) for stem in reu_stems):
                continue

            l_cho, l_jung, l_jong = decompose_fn(left[-1])
            r_cho, r_jung, _ = decompose_fn(right[0])
            if l_cho and l_jung == "ㅡ" and l_jong == " " and r_cho == "ㅇ" and r_jung in {"ㅏ", "ㅓ"}:
                return True

    return False


def _is_b_irregular_candidate(cmor: str, cpos: str, decompose_fn, b_stems: Set[str]) -> bool:
    """
    Detect ㅂ 불규칙 candidates from morpheme/POS shape.
    Requires a known ㅂ-irregular stem followed by a vowel-initial ending
    (아/어/으-group).
    """
    if decompose_fn is None or not b_stems:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not any(left.endswith(stem) for stem in b_stems):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags and tags[j + 1] != "NA":
                continue

            l_cho, _, l_jong = decompose_fn(left[-1])
            r_cho, r_jung, _ = decompose_fn(right[0])
            if l_cho and l_jong == "ㅂ":
                # ㅜ covers endings the annotator pre-resolved with the
                # irregular 우 folded in (아쉽+운, 춥+울, 즐겁+움); no regular
                # ending is 우-initial, so this only fires for ㅂ-irregulars.
                if r_cho == "ㅇ" and r_jung in {"ㅏ", "ㅓ", "ㅡ", "ㅜ"}:
                    return True
                # JAUM-only endings in CMOR (e.g., ...+ㄴ, ...+ㄹ, ...+ㅁ) should
                # also be treated as ㅂ-irregular candidates:
                # 쉽+ㄴ, 부담스럽+ㄴ, 아름답+ㅁ, etc.
                if right and right[0] in {"ㄴ", "ㄹ", "ㅁ"}:
                    return True

    return False


def _is_d_irregular_candidate(cmor: str, cpos: str, decompose_fn, d_stems: Set[str]) -> bool:
    """
    Detect ㄷ 불규칙 candidates from morpheme/POS shape.
    Requires:
    - predicate-like eojeol
    - known ㄷ-irregular stem morpheme boundary
    - following vowel-initial ending/suffix
    """
    if decompose_fn is None or not d_stems:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    right_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA", "XSV", "XSA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not any(left.endswith(stem) for stem in d_stems):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in right_tags:
                continue

            l_cho, _, l_jong = decompose_fn(left[-1])
            r_cho, _, _ = decompose_fn(right[0])
            if l_cho and l_jong == "ㄷ" and r_cho == "ㅇ":
                return True

    return False


def _is_s_irregular_candidate(cmor: str, cpos: str, decompose_fn, s_stems: Set[str]) -> bool:
    """
    Detect ㅅ 불규칙 candidates from morpheme/POS shape.
    Requires:
    - predicate-like eojeol
    - known ㅅ-irregular stem morpheme boundary
    - following vowel-initial ending
    """
    if decompose_fn is None or not s_stems:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    right_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not any(left.endswith(stem) for stem in s_stems):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in right_tags:
                continue

            l_cho, _, l_jong = decompose_fn(left[-1])
            r_cho, _, _ = decompose_fn(right[0])
            if l_cho and l_jong == "ㅅ" and r_cho == "ㅇ":
                return True

    return False


def _is_h_irregular_candidate(cmor: str, cpos: str, decompose_fn, h_stems: Set[str]) -> bool:
    """
    Detect ㅎ 불규칙 candidates from morpheme/POS shape.
    Requires a known ㅎ-irregular stem followed by 아/어/았/었 group endings.
    """
    if decompose_fn is None or not h_stems:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not any(left.endswith(stem) for stem in h_stems):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue

            l_cho, _, l_jong = decompose_fn(left[-1])
            r_cho, r_jung, _ = decompose_fn(right[0])
            if l_cho and l_jong == "ㅎ" and r_cho == "ㅇ" and r_jung in {"ㅏ", "ㅓ"}:
                return True

    return False


def _is_h_drop_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect label-only ㅎ 탈락 candidates for 놓- contraction context:
      놓+아/았(/어/었) -> 놔/놨 ...

    This detector is for analysis labeling only and does not change reconstruction.
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue
            if left.endswith("놓") and right.startswith(("아", "어", "았", "었")):
                return True

    return False


def _is_u_irregular_pu_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect ㅜ 불규칙(푸다) candidates from morpheme/POS shape.
    Require stem '푸' followed by 어/었-group endings in predicate context.
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not left.endswith("푸"):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue
            if right.startswith("어") or right.startswith("었"):
                return True

    return False


def _is_si_eoyo_to_seyo_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect honorific polite long form candidates:
      ...시(EP)+어요 (or ...시(EP)+어+요)
    and lexical honorific stem:
      계시(VV)+어요 (or 계시(VV)+어+요)
      주무시(VV)+어요 (or 주무시(VV)+어+요)
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))
    lexical_honorific_si = {"계시", "주무시"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not left.endswith("시"):
                continue
            if j >= len(tags):
                continue

            # Canonical honorific prefinal ending.
            if tags[j] == "EP":
                if right.startswith("어요"):
                    return True
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith("요"):
                    return True

            # Lexical honorific stems (VV/VA/VX) should also be treated
            # as 시어요 축약 target.
            if tags[j] in {"VV", "VA", "VX"} and any(left.endswith(stem) for stem in lexical_honorific_si):
                if right.startswith("어요"):
                    return True
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith("요"):
                    return True

    return False


def _is_np_eui_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun+genitive short-form candidates:
      나+의 (NP+JKG) -> 내
      저+의 (NP+JKG) -> 제
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if tags[j] == "NP" and tags[j + 1] == "JKG" and parts[j] in {"나", "저"} and parts[j + 1] == "의":
                return True
    return False


def _is_nugu_ga_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun contraction candidate:
      누구+가 (NP+JKS/JKC) -> 누가
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if (
                tags[j] == "NP"
                and tags[j + 1] in {"JKS", "JKC"}
                and parts[j] == "누구"
                and parts[j + 1] == "가"
            ):
                return True
    return False


def _is_geugeos_i_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun short-form candidate:
      그것+이 (NP+JKS/JKC) -> 그게
    Label-only for analysis (does not change reconstruction).
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if (
                parts[j] == "그것"
                and tags[j] == "NP"
                and parts[j + 1] == "이"
                and tags[j + 1] in {"JKS", "JKC"}
            ):
                return True
    return False


def _is_na_ege_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun short-form candidate:
      나+에게 (NP+JKB) -> 내게
      너+에게 (NP+JKB) -> 네게
    Label-only for analysis (does not change reconstruction).
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if tags[j] == "NP" and tags[j + 1] == "JKB" and parts[j] in {"나", "너"} and parts[j + 1] == "에게":
                return True
    return False


def _is_mueot_inga_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun short-form candidate:
      무엇+이+ㄴ가 (NP+VCP/VCN+E*) -> 무언가
    Label-only for analysis (does not change reconstruction).
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 3:
            continue
        for j in range(m - 2):
            if (
                parts[j] == "무엇"
                and tags[j] == "NP"
                and parts[j + 1] == "이"
                and tags[j + 1] in {"VCP", "VCN"}
                and parts[j + 2].startswith("ㄴ가")
                and tags[j + 2] in ending_tags
            ):
                return True
    return False


def _is_jagi_eui_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun short-form candidate:
      자기+의 (NP+JKG) -> 제
    Label-only for analysis (does not change reconstruction).
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if tags[j] == "NP" and tags[j + 1] == "JKG" and parts[j] == "자기" and parts[j + 1] == "의":
                return True
    return False


def _is_waenyahamyeon_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect lexicalized short-form candidate:
      왜냐하면 (MAG) -> 왜냐면
    Label-only for analysis (does not change reconstruction).
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        for j in range(m):
            if parts[j] == "왜냐하면" and tags[j] == "MAG":
                return True
    return False


def _is_mueot_r_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect pronoun contraction candidate:
      무엇+ㄹ / 무엇+을 (NP+JKO) -> 뭘
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if tags[j] == "NP" and tags[j + 1] == "JKO" and parts[j] == "무엇" and parts[j + 1] in {"ㄹ", "을"}:
                return True
    return False


def _is_wonhaji_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect lexicalized contraction candidate:
      원+하+지 (NNG+XSV+EC/EF) -> 원치
    Label-only for analysis (does not change reconstruction).
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 3:
            continue
        for j in range(m - 2):
            if parts[j] != "원" or tags[j] != "NNG":
                continue
            if parts[j + 1] != "하" or tags[j + 1] not in {"XSV", "VV", "VX", "XSA"}:
                continue
            if tags[j + 2] not in ending_tags:
                continue
            if parts[j + 2].startswith("지"):
                return True
    return False


def _is_geot_i_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect bound noun contraction candidate:
      것+이 (NNB+JKS/JKC) -> 게
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 2:
            continue
        for j in range(m - 1):
            if tags[j] == "NNB" and tags[j + 1] in {"JKS", "JKC"} and parts[j] == "것" and parts[j + 1] == "이":
                return True
    return False


def _is_geot_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect bound noun '것' short-form candidates:
      것+이+ㅂ니다 -> 겁니다
      것+이+라고 -> 거라고
      것+이+다 -> 거다
      거+이+죠 -> 거죠
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    right_prefixes = (
        "ㅂ",
        "다",
        "ㄴ다",
        "라고",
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
        "죠",
    )

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 3:
            continue
        for j in range(m - 2):
            if parts[j] not in {"것", "거"} or tags[j] != "NNB":
                continue
            if parts[j + 1] != "이" or tags[j + 1] not in {"VCP", "VCN"}:
                continue
            if tags[j + 2] not in ending_tags:
                continue
            if parts[j + 2].startswith(right_prefixes):
                return True
    return False


def _is_teo_ida_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect lexicalized 터이다 short-form candidates:
      터+이+ㄴ데 -> 텐데
      터+이+니까 -> 테니까
      터+이+니 -> 테니
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        parts = [p for p in cmor_tokens[i].split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cpos_tokens[i].split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 3:
            continue
        for j in range(m - 2):
            if parts[j] != "터" or tags[j] != "NNB":
                continue
            if parts[j + 1] != "이" or tags[j + 1] not in {"VCP", "VCN"}:
                continue
            if tags[j + 2] not in ending_tags:
                continue
            if parts[j + 2].startswith(("ㄴ데", "니까", "니", "지")):
                return True
    return False


def _is_ha_eo_contraction_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect 하+아/어(았/었) contraction candidates:
      ...하+아... / ...하+어... / ...하+았... / ...하+었...
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            # X+아/어/여야+하+겠... auxiliary omission pattern
            if j + 3 < len(parts):
                mid = parts[j + 1]
                aux = parts[j + 2]
                nxt = parts[j + 3]
                if (
                    tags[j] in pred_tags
                    and tags[j + 1] in {"EC", "EF"}
                    and mid.startswith(("아야", "어야", "여야"))
                    and aux == "하"
                    and tags[j + 2] in pred_tags
                    and tags[j + 3] == "EP"
                    and nxt.startswith("겠")
                ):
                    return True
            if not left.endswith("하"):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue
            if right.startswith(("아", "어", "았", "었", "여")):
                return True

    return False


def _is_yeo_irregular_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect 여 불규칙 label candidates around 하- stems:
      ...하+아... / ...하+어... / ...하+았... / ...하+었... / ...하+여...

    This is label-only detection so rows can be marked as:
      여 불규칙|하다 축약
    when both conditions apply.
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2:
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not (left == "하" or left.endswith("하")):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue
            if right.startswith(("아", "어", "았", "었", "여")):
                return True

    return False


def _is_ae_irregular_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect 애 불규칙 candidates:
      그러+어..., 이러+어..., 저러+어..., 어쩌+어..., 어떠+어...
      그러+하+게..., 이러+하+게..., 저러+하+게..., 어떠+하+게...
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    eo_stems = ("그러", "이러", "저러", "어쩌", "어떠")
    ha_ge_stems = ("그러", "이러", "저러", "어떠")

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            # ...러/떠 + 어/었...
            if any(left.endswith(st) for st in eo_stems):
                if j < len(tags) and tags[j] not in pred_tags:
                    # allow lexical roots like XR only for ...+하+게 pattern below
                    pass
                else:
                    if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                        continue
                    if right.startswith(("어", "었")):
                        return True

            # ...러/떠 + 하 + 게...
            if j + 2 < len(parts) and any(left.endswith(st) for st in ha_ge_stems):
                third = parts[j + 2]
                if right != "하" or not third.startswith("게"):
                    continue
                if tags:
                    if j + 1 >= len(tags) or tags[j + 1] not in {"XSA", "XSV", "VV", "VA"}:
                        continue
                    if j + 2 >= len(tags) or tags[j + 2] not in ending_tags:
                        continue
                return True

    return False


def _is_doeeo_short_candidate(cmor: str, cpos: str) -> bool:
    """
    Detect 되+어/었 contraction candidates for label-only analysis:
      되+어* -> 되어*   (e.g., 되어, 되어서, 되어도, 되어야)
      되+었* -> 되었*

    This is a morpheme/POS-based detector and does not change reconstruction.
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not left.endswith("되"):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue
            if right.startswith(("어", "었")):
                return True

    return False


def _is_i_drop_candidate(cmor: str, cpos: str, decompose_fn) -> bool:
    """
    Detect copula-like ㅣ 탈락 candidates:
    - (vowel-final) + 이 + 야/지/면/지만/고 -> ...야/지/면/지만/고
    - (vowel-final) + 이 + 든지 -> ...든지
    - (vowel-final) + 이 + 라고 -> ...라고
    - (vowel-final) + 이 + 라도/라면/라서/니/며/ㄴ가 -> ...라도/라면/라서/니/며/ㄴ가
    - (vowel-final) + 이 + ㄹ까/ㄴ/는/란/라는/라 -> ...
    - 거 + 이 + 다 -> 거다
    """
    if decompose_fn is None:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    # Note: ...이+에요 -> ...예요 is categorized as 반모음화, not ㅣ 탈락.
    right_prefixes = (
        "든지",
        "라고",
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
        "로다",
        "다",
        "기",
        "ㅂ",
        "ㄴ",
        "는",
        "ㄹ까",
        "ㄴ가",
        "는가",
    )

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i] if i < len(cpos_tokens) else ""
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        m = min(len(parts), len(tags))
        if m < 3:
            continue
        for j in range(m - 2):
            # Keep lexicalized pronoun contraction as i-drop:
            # 누구+이+ㄴ가 -> 누군가
            if (
                parts[j] == "누구"
                and j + 2 < m
                and parts[j + 1] == "이"
                and tags[j] == "NP"
                and tags[j + 1] in {"VCP", "VCN"}
                and tags[j + 2] in ending_tags
                and parts[j + 2].startswith("ㄴ가")
            ):
                return True
            # Keep explicit 이+ㄴ... forms (인/인데/인지/인가) out of i-drop:
            # before the adnominal ㄴ the copula stays (수도인, 247:7 in the
            # corpus) — 수돈 is not a form. Interrogative ㄴ가/는가 does drop
            # (언제+이+ㄴ가 -> 언젠가).
            if parts[j + 2].startswith(("ㄴ", "는")):
                if not parts[j + 2].startswith(("ㄴ가", "는가", "냐")):
                    continue
            # Exclude standalone jamo ETN/ETM markers from i-drop detection.
            if parts[j] in {"ㅁ", "ㄴ", "ㄹ", "ㅂ"} and tags[j] in {"ETN", "ETM"}:
                continue
            if parts[j] == "터" and tags[j] == "NNB":
                # 터이다 short forms are handled by a dedicated rule label.
                continue
            if parts[j] == "왜" and parts[j + 1] == "이" and parts[j + 2].startswith("냐"):
                return True
            if parts[j + 1] != "이" or tags[j + 1] not in {"VCP", "VCN"}:
                continue
            if tags[j + 2] not in ending_tags:
                continue
            right = parts[j + 2]
            if parts[j] == "거" and right.startswith("다"):
                return True
            if not right.startswith(right_prefixes):
                continue
            p_cho, _, p_jong = decompose_fn(parts[j][-1])
            if p_cho and p_jong == " ":
                return True

    return False


def _is_semivowel_contraction_candidate(
    cmor: str, cpos: str, decompose_fn, exclude_si_eoyo_boundary: bool = False
) -> bool:
    """
    Detect sample-focused 반모음화/축약 candidates:
    - 리/지/치/이 + 어/었 (e.g., 흐리+어, 떨어지+어, 가르치+어, 보이+어)
    - 오 + 아/았 (e.g., 오+아)
    - 되 + 어요 (e.g., 되+어요)
    """
    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2:
            continue

        if not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            # Keep this as semivowel label candidate even if reconstruction
            # intentionally preserves "아니었..." surface (e.g., 아니었다).
            if left == "아니" and right.startswith("었"):
                if j < len(tags) and tags[j] in {"VCN", "VV", "VA", "VX"}:
                    if j + 1 < len(tags) and tags[j + 1] in ending_tags:
                        return True
            is_copula_i_eoyo = False
            if j < len(tags):
                is_pred = tags[j] in pred_tags
                # Honorific EP '시' + 어/었-series also behaves as semivowel contraction:
                # 하+시+었+다 -> 하셨다
                is_honorific_si = tags[j] == "EP" and left == "시"
                # Copula 이 + 에요 -> 예요 is also treated as semivowel contraction.
                is_copula_i_eoyo = tags[j] in {"VCP", "VCN"} and left == "이" and right.startswith("에요")
                is_copula_i_eot = tags[j] in {"VCP", "VCN"} and left == "이" and right.startswith(("어", "었"))
                if not (is_pred or is_honorific_si):
                    if not (is_copula_i_eoyo or is_copula_i_eot):
                        continue
            if j + 1 < len(tags) and tags[j + 1] not in ending_tags:
                continue
            if is_copula_i_eoyo:
                return True
            if is_copula_i_eot and j > 0:
                p_cho, _, p_jong = decompose_fn(parts[j - 1][-1])
                if p_cho and p_jong == " ":
                    return True

            if exclude_si_eoyo_boundary and left.endswith("시"):
                # Ignore only the local ...시+어요 boundary so that
                # si_eoyo_to_seyo and semivowel labels can still co-exist
                # when another semivowel boundary exists in the same eojeol
                # (e.g., 배우+어+보+시+어요).
                if right.startswith("어요"):
                    continue
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith("요"):
                    continue

            if left.endswith(("리", "지", "치", "이")) and right.startswith(("어", "었")):
                # Exclude copula 이(VCP/VCN)+어/었 from this generic branch.
                # That case is handled separately above with vowel-final gating.
                if left == "이" and j < len(tags) and tags[j] in {"VCP", "VCN"}:
                    pass
                else:
                    return True
            # Generic ㅣ + 어(도/야/요/서)/었 contraction
            # (e.g., 다니+어도, 다니+어서, 붐비+어서)
            l_cho, l_jung, l_jong = decompose_fn(left[-1])
            is_copula_i = left == "이" and j < len(tags) and tags[j] in {"VCP", "VCN"}
            if l_cho and l_jung == "ㅣ" and l_jong == " ":
                if is_copula_i:
                    continue
                if right.startswith("었") or right.startswith(("어서", "어도")):
                    return True
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith(("서", "도")):
                    return True
                if right.startswith("어야"):
                    return True
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith("야"):
                    return True
                # ㅣ + 어요 (e.g., 다니+어요, 피+어요)
                if right.startswith("어요"):
                    return True
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith("요"):
                    return True
                if right == "어" and j + 1 < len(tags) and tags[j + 1] in ending_tags:
                    return True
            # Generic ㅜ + 어(야/요/서/도)/었 contraction (e.g., 주+어야, 세우+어도)
            if l_cho and l_jung == "ㅜ" and l_jong == " ":
                if right.startswith("었") or right.startswith(("어야", "어요", "어서", "어도")):
                    return True
                if right == "어" and j + 2 < len(parts) and parts[j + 2].startswith(("야", "요", "서", "도")):
                    return True
                if right == "어" and j + 1 < len(tags) and tags[j + 1] in ending_tags:
                    return True
                if right == "어" and j + 2 < len(tags) and tags[j + 2] in pred_tags:
                    # e.g., 배우+어+보(+시+어요)
                    return True
            if left.endswith("오") and right.startswith(("아", "았")):
                return True
            # 놓+아/았 -> 놔/놨 style contraction (label-only in compare).
            if left.endswith("놓") and right.startswith(("아", "았", "어", "었")):
                return True
            # 뵈+어/었 -> 봬/뵀 style contraction (label-only in compare).
            if left.endswith("뵈") and right.startswith(("어", "었")):
                return True
            # Generic ㅗ + 아/았 contraction (e.g., 보+아요)
            if l_cho and l_jung == "ㅗ" and l_jong == " " and right.startswith(("아", "았")):
                return True
            if left.endswith("되") and right.startswith("어요"):
                return True

    return False


def _is_reu_irregular_candidate(cmor: str, cpos: str, decompose_fn, reu_stems: Set[str]) -> bool:
    """
    Detect 르 불규칙 candidates from morpheme/POS shape.
    Require ...르 stem followed by vowel-initial 아/어/이 group endings.
    This avoids false positives like:
      모르+겠, 부르+는
    """
    if decompose_fn is None or not reu_stems:
        return False

    cmor_tokens = [tok for tok in cmor.split() if tok]
    cpos_tokens = [tok for tok in cpos.split() if tok] if cpos else []
    n = min(len(cmor_tokens), len(cpos_tokens))

    pred_tags = {"VV", "VA", "VX", "XSV", "XSA"}
    right_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA", "XSV", "XSA"}

    for i in range(n):
        cm = cmor_tokens[i]
        cp = cpos_tokens[i]
        parts = [p for p in cm.split("+") if p and p not in {"ADD", "NULL"}]
        tags = [t for t in cp.split("+") if t and t != "NULL"]
        if len(parts) < 2 or not _is_predicate_like_tags(tags):
            continue

        for j in range(len(parts) - 1):
            left = parts[j]
            right = parts[j + 1]
            if not left or not right:
                continue
            if not any(left.endswith(stem) for stem in reu_stems):
                continue
            if j < len(tags) and tags[j] not in pred_tags:
                continue
            if j + 1 < len(tags) and tags[j + 1] not in right_tags:
                continue

            r_cho, r_jung, _ = decompose_fn(right[0])
            if r_cho == "ㅇ" and r_jung in {"ㅏ", "ㅓ", "ㅣ"}:
                return True

    return False


_SAIT_NOUN_TAGS = {"NNG", "NNP", "NR", "XR"}


def _is_sait_siot_candidate(cmor: str, cpos: str) -> bool:
    """A run of two or more noun morphemes whose 사이시옷 spelling is registered.

    담배(NNG)+불(NNG) -> 담뱃불. A single-token compound whose form is not itself a
    headword (이마살) is a defective analysis, not a site, so a run of two is
    required — the same condition the generator applies.
    """
    from .lexicon import sait_siot

    parts = [p for p in cmor.split("+") if p]
    tags = [t for t in cpos.split("+") if t]
    if len(parts) != len(tags):
        return False
    table = sait_siot()
    n = len(parts)
    for i in range(n):
        if tags[i] not in _SAIT_NOUN_TAGS:
            continue
        base = parts[i]
        for j in range(i + 1, n):
            if tags[j] not in _SAIT_NOUN_TAGS:
                break
            base += parts[j]
            if base in table:
                return True
    return False


def find_rule_hits(
    cmor: str,
    sent: str,
    cpos: str,
    rule_map: Dict[str, Set[str]],
    decompose_fn,
) -> List[str]:
    text = f"{cmor} {sent}"
    hits: List[str] = []
    for name, toks in rule_map.items():
        if name in {"d_irregular", "s_irregular", "b_irregular", "h_irregular", "u_irregular_pu", "reu_irregular"}:
            continue
        if toks and any(tok in text for tok in toks):
            hits.append(name)
    d_stems = rule_map.get("d_irregular", set())
    if _is_d_irregular_candidate(cmor, cpos, decompose_fn, d_stems):
        hits.append("d_irregular")
    s_stems = rule_map.get("s_irregular", set())
    if _is_s_irregular_candidate(cmor, cpos, decompose_fn, s_stems):
        hits.append("s_irregular")
    b_stems = rule_map.get("b_irregular", set())
    if _is_b_irregular_candidate(cmor, cpos, decompose_fn, b_stems):
        hits.append("b_irregular")
    h_stems = rule_map.get("h_irregular", set())
    if _is_h_irregular_candidate(cmor, cpos, decompose_fn, h_stems):
        hits.append("h_irregular")
    if _is_h_drop_candidate(cmor, cpos):
        hits.append("h_drop")
    if _is_u_irregular_pu_candidate(cmor, cpos):
        hits.append("u_irregular_pu")
    si_hit = _is_si_eoyo_to_seyo_candidate(cmor, cpos)
    if si_hit:
        hits.append("si_eoyo_to_seyo")
    if _is_np_eui_short_candidate(cmor, cpos):
        hits.append("np_eui_short")
    if _is_nugu_ga_short_candidate(cmor, cpos):
        hits.append("nugu_ga_short")
    if _is_geugeos_i_short_candidate(cmor, cpos):
        hits.append("geugeos_i_short")
    if _is_na_ege_short_candidate(cmor, cpos):
        hits.append("na_ege_short")
    if _is_mueot_inga_short_candidate(cmor, cpos):
        hits.append("mueot_inga_short")
    if _is_jagi_eui_short_candidate(cmor, cpos):
        hits.append("jagi_eui_short")
    if _is_waenyahamyeon_short_candidate(cmor, cpos):
        hits.append("waenyahamyeon_short")
    if _is_mueot_r_short_candidate(cmor, cpos):
        hits.append("mueot_r_short")
    if _is_wonhaji_short_candidate(cmor, cpos):
        hits.append("wonhaji_short")
    if _is_geot_i_short_candidate(cmor, cpos):
        hits.append("geot_i_short")
    if _is_geot_short_candidate(cmor, cpos):
        hits.append("geot_short")
    if _is_teo_ida_short_candidate(cmor, cpos):
        hits.append("teo_ida_short")
    if _is_yeo_irregular_candidate(cmor, cpos):
        hits.append("yeo_irregular")
    if _is_ha_eo_contraction_candidate(cmor, cpos):
        hits.append("ha_eo_contraction")
    if _is_ae_irregular_candidate(cmor, cpos):
        hits.append("ae_irregular")
    if _is_doeeo_short_candidate(cmor, cpos):
        hits.append("doeeo_short")
    if _is_i_drop_candidate(cmor, cpos, decompose_fn):
        hits.append("i_drop")
    if _is_semivowel_contraction_candidate(cmor, cpos, decompose_fn, exclude_si_eoyo_boundary=si_hit):
        hits.append("semivowel_contraction")
    reu_stems = rule_map.get("reu_irregular", set())
    if _is_reu_irregular_candidate(cmor, cpos, decompose_fn, reu_stems):
        hits.append("reu_irregular")
    if _is_l_drop_candidate(cmor, cpos, decompose_fn):
        hits.append("l_drop")
    if _is_eu_drop_candidate(cmor, cpos, decompose_fn, reu_stems):
        hits.append("eu_drop")
    if _is_sait_siot_candidate(cmor, cpos):
        hits.append("sait_siot")
    return hits


def format_rule_key(hits: List[str]) -> str:
    if not hits:
        return "미분류"
    return "|".join(RULE_DISPLAY.get(h, h) for h in hits)


def format_rules(labels: List[str]) -> str:
    return "|".join(labels) if labels else "미분류"


def has_pronoun_genitive_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] == "NP" and tags[i + 1] == "JKG" and parts[i] in {"나", "저", "너"} and parts[i + 1] == "의":
            return True
    return False


def has_pronoun_dative_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] == "NP" and tags[i + 1] == "JKB" and parts[i] in {"나", "너"} and parts[i + 1] == "에게":
            return True
    return False


def has_mueot_inga_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    for i in range(n - 2):
        if parts[i] == "무엇" and parts[i + 1] == "이" and parts[i + 2].startswith("ㄴ가"):
            if tags[i] == "NP" and tags[i + 1] in {"VCP", "VCN"} and tags[i + 2] in ending_tags:
                return True
    return False


def has_nugu_ga_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] == "누구" and parts[i + 1] == "가" and tags[i] == "NP" and tags[i + 1] in {"JKS", "JKC"}:
            return True
    return False


def has_i_drop_nji_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    ending_tags = {"EP", "EF", "EC", "ETN", "ETM", "NA"}
    for i in range(n - 2):
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        if tags[i + 2] in ending_tags and parts[i + 2].startswith(("ㄴ지", "는지")):
            return True
    return False


_JUNMAL_LEFT_TAGS = {"NNG", "NNP", "NR", "XR", "NP", "XPN"}
_JUNMAL_STEM_TAGS = {"VV", "VA", "VX", "XSV", "XSA"}


def _i_count(text: str) -> int:
    return sum(1 for ch in text if "가" <= ch <= "힣" and decompose(ch)[1] == "ㅣ")


def _predicate_junmal_drops_i(cmor_tok: str, cpos_tok: str) -> bool:
    """A registered predicate 준말 that loses a ㅣ (재미있 -> 재밌).

    ㅣ 탈락 is not only the copula: 재미있->재밌 drops the ㅣ of 있 the same way
    문제이고->문제고 drops the copula's. The 준말 is lexical (`junmal_stem_swaps`),
    so 맛있다, which has no 준말, is not caught; among the registered pairs only
    those where the contraction removes a ㅣ count (댕가당->댕강 does not).
    """
    from .lexicon import junmal_stem_swaps

    swaps = junmal_stem_swaps()
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for j in range(n):
        if tags[j] not in _JUNMAL_STEM_TAGS:
            continue
        base = ""
        for i in range(j, -1, -1):
            if i < j and tags[i] not in _JUNMAL_LEFT_TAGS:
                break
            base = parts[i] + base
            jun = swaps.get(base)
            if jun and _i_count(base) > _i_count(jun):
                return True
    return False


def has_local_i_drop_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    if n >= 2 and parts[0] == "이" and tags[0] in {"VCP", "VCN"} and parts[1].startswith(("라는", "란", "라")):
        return True
    if _predicate_junmal_drops_i(cmor_tok, cpos_tok):
        return True
    # Copula 이(VCP) before an 이-initial ending: one of the doubled 이 elides
    # (신문+이+이든 -> 신문이든). A ㅣ is dropped, so it is ㅣ 탈락 too, and
    # unlike the vowel-host case it applies after a consonant (신문 ends in ㄴ).
    for i in range(n - 1):
        if parts[i] == "이" and tags[i] == "VCP" and parts[i + 1].startswith("이") \
                and tags[i + 1] in {"EC", "EF", "ETM", "ETN"}:
            return True
    for i in range(n - 2):
        if parts[i] == "왜" and parts[i + 1] == "이" and tags[i + 1] in {"VCP", "VCN"} and parts[i + 2].startswith("냐"):
            return True
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        right = parts[i + 2]
        right_tag = tags[i + 2]
        if right_tag == "JX" and right.startswith("야말로"):
            return True
        # After a vowel-final host the copula may drop before any ending — the
        # earlier whitelist (구나/건/었/라고/든) was patched one ending at a time
        # and left out ㄴ데, 거나, 네요 and the rest. The choice is phonological,
        # keyed on the host's coda, not on the ending. 에요/어요 is excluded: the
        # copula fuses there (최고+이+에요 -> 최고예요), which 반모음화 covers.
        # ETM is excluded above to protect the adnominal ㄴ (수도인), but the
        # 라는/란 endings do drop the copula after a vowel-final host.
        if right_tag in {"EP", "EF", "EC", "ETN", "NA"} and not right.startswith(("에요", "어요")) \
                or (right_tag == "ETM" and right.startswith(("라는", "란"))):
            # A trailing symbol run (하얄라+(+23+)) is not pronounced as part
            # of the host; walk back to the nearest hangul morpheme. An
            # anonymization token (<name>) hides the coda, so both forms are
            # possible and the site still counts.
            j = i
            while j >= 0 and tags[j] in {"SS", "SYMBOL", "SN", "SL", "SW", "SH", "SF"}:
                j -= 1
            host = parts[j] if j >= 0 else ""
            # Anonymization token, whole (<name>) or split into < name 1 >
            # (host is >, with a matching < earlier).
            if (host.startswith("<") and host.endswith(">")) or (
                host == ">" and any(p == "<" for p in parts[:j])
            ):
                return True
            cho, _v, jong = decompose(host[-1]) if host else ("", "", "")
            if cho and jong == " ":
                return True
    return False


def has_an_ieyo_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] == "아니" and parts[i + 1].startswith("에요"):
            return True
    return False


def has_ha_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] not in {"XSV", "XSA", "VV", "VA"}:
            continue
        if tags[i + 1] not in {"EC", "EF"}:
            continue
        if not parts[i + 1].startswith(("게", "도록", "다가", "지")):
            continue
        # The 하 may be its own morpheme (원+하+지) or the tail of the stem
        # (원하+지) — the KLUE annotation style keeps it in the stem, which is
        # why these sites went unlabeled and unscored.
        if parts[i] == "하" and i >= 1:
            return True
        if parts[i].endswith("하") and len(parts[i]) >= 2:
            return True
    return False


def has_hayeo_contraction_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i + 1] not in {"EP", "EF", "EC", "ETN", "ETM"}:
            continue
        if not parts[i].endswith("하"):
            continue
        # A 여/였 ending only ever attaches to a 하 stem, so the string alone
        # is decisive even under a mistagged stem (더하/MAG + 여).
        if parts[i + 1].startswith(("여", "였")):
            return True
    return False


def has_geot_particle_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """것/거 + 은/을/이: 것은~건, 것을~걸, 것이~게 (거이 -> 게 6:0)."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] not in {"것", "거"} or tags[i] not in {"NNB", "NNG"}:
            continue
        right, r_tag = parts[i + 1], tags[i + 1]
        if (right in {"은", "이나"} and r_tag == "JX") \
                or (right in {"을", "ㄹ"} and r_tag == "JKO") \
                or (right == "이" and r_tag in {"JKS", "JKC"}):
            return True
    return False


def has_particle_contraction_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """조사 축약: a particle cliticizes/fuses onto its host.

      모음종결 조사 + 는(JX)  에는~엔, 보다는~보단  (는 -> ㄴ coda)
      데(NNB)+에(JKB)+다(JX)  데에다~데다
      기(ETN) + 를(JKO)       기를~길   (를 -> ㄹ coda)
      지(EF/EC) + 요(JX)      지요~죠   (요 fuses)
      고는(EC)                고는~곤   (fused 는 -> ㄴ coda)
    """
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        left, right = parts[i], parts[i + 1]
        if tags[i] == "JKB" and right == "는" and tags[i + 1] == "JX"                 and left and "가" <= left[-1] <= "힣":
            cho, _v, jong = decompose(left[-1])
            if cho and jong == " ":
                return True
        if left == "데" and tags[i] == "NNB" and right == "에" and tags[i + 1] == "JKB"                 and i + 2 < n and parts[i + 2] == "다" and tags[i + 2] == "JX":
            return True
        if left == "기" and tags[i] == "ETN" and right == "를" and tags[i + 1] == "JKO":
            return True
        if left == "지" and tags[i] in {"EF", "EC"} and right == "요" and tags[i + 1] == "JX":
            return True
    for i in range(n):
        if parts[i] == "고는" and tags[i] == "EC":
            return True
    return False


def has_eoji_semivowel_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """어지(VX) after a vowel-final stem is the same merge site as a bare 어."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] not in {"VV", "VA", "XSV", "XSA"} or tags[i + 1] != "VX":
            continue
        if not parts[i + 1].startswith("어") or not parts[i]:
            continue
        cho, jung, jong = decompose(parts[i][-1])
        if cho and jong == " " and jung in {"ㅗ", "ㅜ", "ㅣ", "ㅚ"}:
            return True
    return False


def has_ryeo_ha_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """'-려(고) 하다' before a 다-ending may drop the 하 ('-려다')."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 2):
        if parts[i] in {"려", "으려", "려고"} and tags[i] == "EC"                 and parts[i + 1] == "하" and tags[i + 1] in {"VV", "VX"}                 and parts[i + 2].startswith("다") and tags[i + 2] in {"EC", "EF"}:
            return True
    return False


def has_ha_aspirate_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """맞춤법 제40항 거센소리: 고발+하+기 -> 고발키 (voiced-final host)."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    heads = ("기", "게", "건대", "도록", "지", "고자", "다")
    for i in range(1, n - 1):
        if parts[i] != "하" or tags[i] not in {"XSV", "XSA", "VV", "VA", "VX"}:
            continue
        if not parts[i + 1].startswith(heads):
            continue
        prev = parts[i - 1]
        if not prev or not ("가" <= prev[-1] <= "힣"):
            continue
        _cho, _jung, jong = decompose(prev[-1])
        if jong in {" ", "ㄴ", "ㄹ", "ㅁ", "ㅇ"}:
            return True
    return False


def has_mueot_ro_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """무엇+(으)로 -> 뭘로, 무엇+이+ㄹ까 -> 뭘까."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] != "무엇" or tags[i] != "NP":
            continue
        if parts[i + 1] in {"으로", "로"} and tags[i + 1] == "JKB":
            return True
        if parts[i + 1] == "이" and tags[i + 1] in {"VCP", "VCN"}                 and i + 2 < n and parts[i + 2].startswith("ㄹ까"):
            return True
    return False


def has_geot_ro_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """이/그/저것+(으)로 -> 이걸로/그걸로/저걸로."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] in {"이것", "그것", "저것"} and tags[i] == "NP"                 and parts[i + 1] in {"으로", "로"} and tags[i + 1] == "JKB":
            return True
    return False


def has_d_context_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    """닫+아+나(VX): the auxiliary fixes 달아나다, a ㄷ-irregular realization."""
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 2):
        if parts[i] == "닫" and tags[i] == "VV" and parts[i + 1] == "아"                 and tags[i + 1] == "EC" and parts[i + 2] == "나" and tags[i + 2] in {"VX", "VV"}:
            return True
    return False


def has_mala_short_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if parts[i] == "말" and tags[i] in {"VV", "VX"} and parts[i + 1] == "아" and tags[i + 1] in {"EC", "EF"}:
            return True
    return False


def bonmal_compound_at(parts: List[str], tags: List[str], i: int) -> bool:
    """Is parts[i] + 어 + parts[i+2] a 본말 the dictionary registers?

    표준국어대사전 lists 내어놓다 and 내어보내다 but not 내어주다 or 내어세우다,
    so the pair cannot be read off the shape of the stem.
    """
    if i + 2 >= min(len(parts), len(tags)):
        return False
    if tags[i] not in {"VV", "VA", "VX"} or tags[i + 1] not in {"EC", "EF"}:
        return False
    if tags[i + 2] not in {"VV", "VX"}:
        return False
    if parts[i + 1] != "어":
        return False
    try:
        from ksurf.lexicon import bonmal_junmal
    except Exception:
        return False
    return (parts[i] + "어" + parts[i + 2] + "다") in bonmal_junmal()


def has_eo_drop_candidate(cmor_tok: str, cpos_tok: str) -> bool:
    parts = split_morph_parts(cmor_tok)
    tags = split_pos_tags(cpos_tok)
    n = min(len(parts), len(tags))
    for i in range(n - 1):
        if tags[i] not in {"VV", "VA", "VX", "XSV", "XSA"}:
            continue
        if tags[i + 1] not in {"EC", "EF", "ETN", "ETM"}:
            continue
        if parts[i].endswith(("내", "네", "대", "데")) and parts[i + 1].startswith(("어야", "어서", "어요", "어도")):
            return True
        # 내+어+보내+ㄴ has no other multi-answer label, so without this the
        # generator returns the gold alone and 내어보낸 is lost — while
        # 내+어+놓+았+다 keeps its pair only because 반모음화 happens to apply.
        if bonmal_compound_at(parts, tags, i):
            return True
    return False


def normalize_benchmark_rules(
    rules: str,
    cmor_tok: str,
    cpos_tok: str,
    *,
    include_hayeo_contraction: bool = True,
) -> str:
    """Apply EMNLP-local benchmark label aliases and missed multi-answer labels."""
    labels = split_rules(rules)
    normalized: List[str] = []
    for label in labels:
        if label == "왜냐하면 준말":
            continue
        if label == "나/저+의 준말":
            label = "나/저/너+의 준말"
        if label == "나에게 준말":
            label = "나/너에게 준말"
        if label not in normalized:
            normalized.append(label)
    if has_pronoun_genitive_short_candidate(cmor_tok, cpos_tok) and "나/저/너+의 준말" not in normalized:
        normalized.append("나/저/너+의 준말")
    if has_pronoun_dative_short_candidate(cmor_tok, cpos_tok) and "나/너에게 준말" not in normalized:
        normalized.append("나/너에게 준말")
    if has_mueot_inga_short_candidate(cmor_tok, cpos_tok) and "무엇+이+ㄴ가 준말" not in normalized:
        normalized.append("무엇+이+ㄴ가 준말")
    if has_nugu_ga_short_candidate(cmor_tok, cpos_tok) and "누구+가 준말" not in normalized:
        normalized.append("누구+가 준말")
    if has_i_drop_nji_candidate(cmor_tok, cpos_tok) and "ㅣ 탈락" not in normalized:
        normalized.append("ㅣ 탈락")
    if has_local_i_drop_candidate(cmor_tok, cpos_tok) and "ㅣ 탈락" not in normalized:
        normalized.append("ㅣ 탈락")
    if has_an_ieyo_candidate(cmor_tok, cpos_tok) and "반모음화" not in normalized:
        normalized.append("반모음화")
    if include_hayeo_contraction and has_hayeo_contraction_candidate(cmor_tok, cpos_tok):
        if "여 불규칙" not in normalized:
            normalized.append("여 불규칙")
        if "하다 축약" not in normalized:
            normalized.append("하다 축약")
    if has_ha_short_candidate(cmor_tok, cpos_tok) and "하 준말" not in normalized:
        normalized.append("하 준말")
    if has_mala_short_candidate(cmor_tok, cpos_tok) and "말아 준말" not in normalized:
        normalized.append("말아 준말")
    if has_eo_drop_candidate(cmor_tok, cpos_tok) and "어 탈락" not in normalized:
        normalized.append("어 탈락")
    if has_geot_particle_short_candidate(cmor_tok, cpos_tok) and "것 준말" not in normalized:
        normalized.append("것 준말")
    if has_particle_contraction_candidate(cmor_tok, cpos_tok) and "조사 축약" not in normalized:
        normalized.append("조사 축약")
    if has_eoji_semivowel_candidate(cmor_tok, cpos_tok) and "반모음화" not in normalized:
        normalized.append("반모음화")
    if has_ryeo_ha_candidate(cmor_tok, cpos_tok) and "하 준말" not in normalized:
        normalized.append("하 준말")
    if has_ha_aspirate_candidate(cmor_tok, cpos_tok) and "하 준말" not in normalized:
        # 제40항 거센소리 (고발키로) folds under the existing 하 준말 label:
        # both are 하-reduction alternations at the same site.
        normalized.append("하 준말")
    if has_mueot_ro_short_candidate(cmor_tok, cpos_tok) and "무엇+ㄹ 축약" not in normalized:
        normalized.append("무엇+ㄹ 축약")
    if has_geot_ro_short_candidate(cmor_tok, cpos_tok) and "것 준말" not in normalized:
        normalized.append("것 준말")
    if has_d_context_candidate(cmor_tok, cpos_tok) and "ㄷ 불규칙" not in normalized:
        normalized.append("ㄷ 불규칙")
    return format_rules(normalized)


def _semantic_adjust(labels: List[str], cmor_tok: str, cpos_tok: str, surface: str) -> List[str]:
    """Fix labels on lexically ambiguous stems.

    The shape-based detectors label 묻+었+다 as ㄷ 불규칙 whichever reading the
    surface shows, but gold 묻었다 realizes the *regular* reading — no
    alternation happened there. When the stem's readings realize divergent
    surfaces, tag the row 의미 판별 and keep an irregular-class label only when
    the supplied surface actually shows that reading.
    """
    from . import lexicon
    from .engine import UnsupportedRealizationClass, realize_as
    from .types import Morpheme

    try:
        morphs = Morpheme.parse(cmor_tok, cpos_tok)
    except ValueError:
        return labels
    if not morphs:
        return labels
    readings = lexicon.readings_for(morphs[0].form, morphs[0].pos)
    if not readings:
        return labels
    if len(readings) == 1:
        # POS already pins the lexeme — no 의미 판별, but the class label must
        # still name that reading's class (누르다02 VA is 러, not 르)
        cls = readings[0]["realization_class"]
        if cls == "reo_irregular" and "르 불규칙" in labels:
            return [l for l in labels if l != "르 불규칙"] + ["러 불규칙"]
        return labels
    surfaces = {}
    for e in readings:
        try:
            surfaces[e["realization_class"]] = realize_as(list(morphs), e["realization_class"])
        except (UnsupportedRealizationClass, Exception):
            continue
    if len(set(surfaces.values())) < 2:
        return labels
    out = list(labels)
    if "의미 판별" not in out:
        out.append("의미 판별")
    bare = re.sub(r"[^가-힣]", "", surface or "")
    matched = None
    for cls, surf in surfaces.items():
        if bare and bare == re.sub(r"[^가-힣]", "", surf or ""):
            matched = cls
            break
    label_of_cls = {
        "digeut_irregular": "ㄷ 불규칙",
        "bieup_irregular": "ㅂ 불규칙",
        "reu_irregular": "르 불규칙",
        "reo_irregular": "러 불규칙",
    }
    if matched == "regular":
        # gold realizes the regular reading: the irregular-class label would
        # name an alternation that did not happen
        out = [l for l in out if l not in ("ㄷ 불규칙", "ㅂ 불규칙")]
    elif matched in label_of_cls:
        if matched == "reo_irregular":
            # the shape detector can only guess 르; the realized surface says 러
            out = [l for l in out if l != "르 불규칙"]
        elif matched == "reu_irregular":
            out = [l for l in out if l != "러 불규칙"]
        if label_of_cls[matched] not in out:
            out.append(label_of_cls[matched])
    return out


def labels_for(cmor_tok: str, cpos_tok: str, surface: str) -> List[str]:
    """Alternation labels for one eojeol, keyed on a surface the caller supplies.

    Pass the observed gold to reproduce the benchmark's labels, or the engine's
    own realization when there is no gold.
    """
    rule_map = build_rule_map(_rules)
    hits = find_rule_hits(cmor_tok, surface, cpos_tok, rule_map, decompose)
    rules = format_rule_key(hits)
    rules = normalize_benchmark_rules(rules, cmor_tok, cpos_tok)
    return _semantic_adjust(split_rules(rules), cmor_tok, cpos_tok, surface)
