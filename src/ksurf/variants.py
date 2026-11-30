"""Other legal realizations of the same morpheme sequence.

The rules emit one surface, but a morpheme sequence usually has more than one
correct realization and nothing in the input says which a writer chose
(`사용하여` / `사용해`, `내놓았다` / `내놨다`). Restoration is judged on whether
the output is *a* legal realization, so the alternatives belong in the result.

Every relation here is applied to the whole set of forms rather than generated
from the morphemes once. Doing it per-relation gives a union, not a product:
for 내+어+놓+았+다, the semivowel relation yields 내어놓았다/내어놨다 and the
어-drop relation yields 내어놓았다/내놓았다, and neither reaches 내놨다, which
needs both rewrites at once.

Relations that turn on lexical facts read them from `ksurf.lexicon`, which is
extracted from 표준국어대사전. 내어놓다 is a headword and 내어주다 is not, so no
rule over the shape of the stem can decide the pair.
"""

from __future__ import annotations

from typing import List, Sequence, Set, Tuple

from .engine import realize, realize_as
from .rules.jamo import check_jaum_token, compose, decompose
from .rules.realize import _is_preserved_compound
from .types import Morpheme

ENDING_TAGS = frozenset({"EP", "EF", "EC", "ETN", "ETM", "NA"})
PREDICATE_TAGS = frozenset({"VV", "VA", "VX"})
# 되(XSV)+어 fuses the same way a verb stem does, so the derivational suffixes
# belong in the semivowel context even though they are not predicate stems.
STEM_TAGS = PREDICATE_TAGS | frozenset({"XSV", "XSA"})
TRAILING_PUNCT = ".,!?;:\"'`“”‘’)]}…"

GEOT_GEO_SWAPS = {
    "NNB": (("것", "거"),),
    # Annotators sometimes tag the bound noun NNG (하+ㄹ+것/NNG+이+ㅁ -> 할거임);
    # the morpheme itself is decisive.
    "NNG": (("것", "거"),),
    "NP": (("이것", "이거"), ("그것", "그거"), ("저것", "저거")),
}


def _forms_and_tags(morphemes: Sequence[Morpheme]) -> Tuple[List[str], List[str]]:
    kept = [m for m in morphemes if m.form and m.form not in {"NULL", "ADD"}]
    return [m.form for m in kept], [m.pos for m in kept]


def _rebuild(forms: Sequence[str], tags: Sequence[str]) -> Tuple[Morpheme, ...]:
    return tuple(Morpheme(f, t) for f, t in zip(forms, tags))


def concatenated(morphemes: Sequence[Morpheme]) -> str:
    """The morphemes joined with jamo merged, before any rule applies."""
    parts, _tags = _forms_and_tags(morphemes)
    return check_jaum_token("".join(parts)) if parts else ""


def geot_geo(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """것 and its colloquial 거 are both legal wherever either occurs.

    Covers the bound noun (것+이+ㄴ데) and the demonstratives tagged NP
    (이것+이+에요). Not applied before the subject/complement particle 이, where
    the contraction is 게 and 거이 is not a written form.

    Swaps the morpheme and re-realizes rather than substituting on the surface,
    because the alternation feeds later contractions: 것+이+ㄴ데 -> 건데,
    거+이+죠 -> 거죠, 이거+이+에요 -> 이거예요.
    """
    parts, tags = _forms_and_tags(morphemes)
    blocked = {
        i
        for i in range(len(parts) - 1)
        if parts[i + 1] == "이" and tags[i + 1].startswith("JK")
    }
    out = set(forms)
    for tag, swaps in GEOT_GEO_SWAPS.items():
        for left, right in swaps:
            for source, target in ((left, right), (right, left)):
                swapped = [
                    target if (p == source and t == tag and i not in blocked) else p
                    for i, (p, t) in enumerate(zip(parts, tags))
                ]
                if swapped == parts:
                    continue
                swapped_morphemes = _rebuild(swapped, tags)
                realized = realize(swapped_morphemes)
                if not realized:
                    continue
                out.add(realized)
                # The 거 swap makes the host vowel-final, so the copula may now
                # drop where it could not on 것: 것+이+ㄴ가 keeps as 것인가 but
                # 거+이+ㄴ가 also contracts to 건가.
                out |= copula_i_drop({realized}, swapped_morphemes)
    return out


def copula_drop_before_si(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """After a vowel-final noun the copula may drop before 시(EP) or 기(ETN).

    Both are attested. Of the seven 이+시 eojeols in the corpus four drop the
    copula (시기세요, 어디세요, 부부신데, 어머니셨어요) and three keep it
    (세이세요, 삼위일체이신, 이하이신); before 기 the same noun goes both ways —
    거리+이+기+ㄴ is written 거리이긴 and 거리+이+기+는 is written 거리긴.
    """
    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    for i in range(len(parts) - 2):
        if parts[i + 1] != "이" or tags[i + 1] != "VCP":
            continue
        follows = (parts[i + 2].startswith("시") and tags[i + 2] == "EP") or (
            parts[i + 2].startswith("기") and tags[i + 2] == "ETN"
        )
        if not follows or not parts[i]:
            continue
        cho, _jung, jong = decompose(parts[i][-1])
        if not cho or jong != " ":
            continue
        realized = realize(_rebuild(parts[: i + 1] + parts[i + 2 :], tags[: i + 1] + tags[i + 2 :]))
        if realized:
            out.add(realized)
    return out


def teo_ida(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """의존명사 터 + 계사 이 contracts to 테: 자랄 터인데 ~ 자랄 텐데.

    The corpus writes 텐데, 테니까, 테지만, 테니 and 테고 across 42 eojeols, so
    the contraction is not tied to one ending. Applied across the set so it
    composes with 하다 축약: 하였을터이고 -> 했을테고.
    """
    parts, tags = _forms_and_tags(morphemes)
    if not any(
        parts[i] == "터" and tags[i] == "NNB" and parts[i + 1] == "이" and tags[i + 1] == "VCP"
        for i in range(len(parts) - 1)
    ):
        return forms
    out = set(forms)
    for form in forms:
        if "터인" in form:
            out.add(form.replace("터인", "텐", 1))
        if "터이" in form:
            out.add(form.replace("터이", "테", 1))
    return out


def _bonmal_site(parts: Sequence[str], tags: Sequence[str], i: int) -> bool:
    from .lexicon import bonmal_junmal

    if i + 2 >= min(len(parts), len(tags)):
        return False
    if tags[i] not in PREDICATE_TAGS or tags[i + 1] not in {"EC", "EF"}:
        return False
    if tags[i + 2] not in {"VV", "VX"} or parts[i + 1] != "어":
        return False
    return (parts[i] + "어" + parts[i + 2] + "다") in bonmal_junmal()


def bonmal_pair(morphemes: Sequence[Morpheme]) -> Set[str]:
    """Both members of a registered 본말/준말 pair, realized from the morphemes.

    Each member's spelling replaces the stem+어 morphemes and the run is
    re-realized, so the ending merges as the rules say (들어오+아 -> 들어와,
    들오+아 -> 들와, never 들오아). The 준말's spelling is the registered one
    (내어놓다 -> 내놓다, 더디어지다 -> 더뎌지다, not 더디지다). Seeds the set for
    eojeols that have no other alternation (내+어+보내+ㄴ); composing with the
    others is left to `eo_drop`.
    """
    from .lexicon import bonmal_junmal

    parts, tags = _forms_and_tags(morphemes)
    out: Set[str] = set()
    pairs = bonmal_junmal()
    for i in range(len(parts)):
        if not _bonmal_site(parts, tags, i):
            continue
        tail = parts[i + 2] + "다"
        junmal = pairs.get(parts[i] + "어" + tail, "")
        spellings = [parts[i] + "어"]
        if junmal.endswith(tail) and len(junmal) > len(tail):
            spellings.append(junmal[: -len(tail)])
        for spelling in spellings:
            realized = realize(
                _rebuild(parts[:i] + [spelling] + parts[i + 2 :], tags[:i] + [tags[i]] + tags[i + 2 :])
            )
            if realized:
                out.add(realized)
    return out


def eo_drop(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """본말/준말 pairs formed by dropping 어 after a ㅐ/ㅔ-final stem.

    내어놓다 is the 본말 of 내놓다 and both inflect, so 내+어+놓+았+다 has four
    correct realizations: 내어놓았다, 내어놨다, 내놓았다, 내놨다.

    Which compounds have the pair is lexical: 표준국어대사전 registers 내어놓다,
    내어던지다, 내어보내다, 으깨어지다, 쪼개어지다 and 캐어묻다, but not 내어주다,
    내어세우다 or 건네어주다. For an unregistered one the expanded form is
    dropped instead of the contracted one being added.
    """
    from .lexicon import bonmal_junmal

    parts, tags = _forms_and_tags(morphemes)
    registry = bonmal_junmal()
    sites: List[Tuple[str, str, bool]] = []
    for i in range(len(parts) - 2):
        if tags[i] not in PREDICATE_TAGS or tags[i + 1] not in ENDING_TAGS:
            continue
        if tags[i + 2] not in {"VV", "VX"}:
            continue
        if not parts[i].endswith(("내", "네", "대", "데")) or parts[i + 1] != "어":
            continue
        lexeme = parts[i] + "어" + parts[i + 2] + "다"
        sites.append((parts[i][-1] + "어", parts[i][-1], lexeme in registry))
    if not sites:
        return forms

    out = set(forms)
    for expanded, contracted, registered in sites:
        for form in list(out):
            if expanded in form:
                out.add(form.replace(expanded, contracted, 1))
        if not registered:
            trimmed = {form for form in out if expanded not in form}
            if trimmed:
                out = trimmed
    return out


def ending_contractions(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Contractions keyed on a morpheme pair rather than a whole lexeme.

      기(ETN) + 는(JX)   -> 긴    하기는 ~ 하긴
      것(NNB) + 으로(JKB) -> 걸로  것으로 ~ 걸로
      다고(EC) + 하(VX)   -> 대    온다고해도 / 온다고하여도 ~ 온대도
    """
    parts, tags = _forms_and_tags(morphemes)
    rewrites: List[Tuple[str, str]] = []
    for i in range(len(parts) - 1):
        left, right = parts[i], parts[i + 1]
        l_tag, r_tag = tags[i], tags[i + 1]
        if left == "기" and l_tag == "ETN" and right == "는" and r_tag == "JX":
            rewrites.append(("기는", "긴"))
        elif left in {"것", "거"} and l_tag == "NNB" and right in {"으로", "로"} and r_tag == "JKB":
            rewrites.append((left + "으로", "걸로"))
        elif left == "다고" and l_tag == "EC" and right == "하" and r_tag in {"VX", "VV"}:
            # 하 surfaces as 해 or 하여 before an 어-ending, so the morpheme pair
            # alone is not enough to locate the site in the surface.
            rewrites.append(("다고해", "대"))
            rewrites.append(("다고하여", "대"))
    if not rewrites:
        return forms
    out = set(forms)
    for source, target in rewrites:
        for form in list(out):
            if source in form:
                out.add(form.replace(source, target, 1))
    return out


def ending_shorts(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Ending pairs the writer may contract freely; both forms are attested.

      지(EF/EC) + 요(JX)   지요 ~ 죠   (해냈겠지요 ~ 해냈겠죠; -죠 = -지요 준말)
      고는(EC)             고는 ~ 곤    (빼고는 ~ 빼곤)
      기(ETN) + 를(JKO)    기를 ~ 길    (타시기를 ~ 타시길)
      것/거 + 이나(JX)      것이나 ~ 거나 (쓰는것이나 ~ 쓰는거나)

    Applied both ways, since the annotation may carry either. The morpheme
    gate fixes the site, so the surface substitution cannot fire on an
    unrelated 거나/죠 elsewhere.
    """
    parts, tags = _forms_and_tags(morphemes)
    pairs: List[Tuple[str, str]] = []
    for i in range(len(parts) - 1):
        left, right = parts[i], parts[i + 1]
        l_tag, r_tag = tags[i], tags[i + 1]
        if left == "지" and l_tag in {"EF", "EC"} and right == "요" and r_tag == "JX":
            pairs.append(("지요", "죠"))
        elif left == "기" and l_tag == "ETN" and right == "를" and r_tag == "JKO":
            pairs.append(("기를", "길"))
        elif left in {"것", "거"} and l_tag in {"NNB", "NNG"} and right == "이나" and r_tag == "JX":
            pairs.append((left + "이나", "거나"))
    for i in range(len(parts)):
        if parts[i] == "고는" and tags[i] == "EC":
            pairs.append(("고는", "곤"))
    if not pairs:
        return forms
    out = set(forms)
    for full, short in pairs:
        for form in list(out):
            if full in form:
                out.add(form.replace(full, short, 1))
            if short in form:
                out.add(form.replace(short, full, 1))
    return out


def copula_i_haplology(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Copula 이(VCP) before an 이-initial ending: the doubled 이 may collapse.

    신문+이+이든 is written 신문이이든 or 신문이든. Unlike copula ㅣ 탈락 this
    is not conditioned on a vowel-final host — the collapse is of two identical
    이 syllables — so it also applies after a consonant (신문 ends in ㄴ).
    """
    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    for i in range(len(parts) - 1):
        if parts[i] != "이" or tags[i] != "VCP":
            continue
        if not parts[i + 1].startswith("이") or tags[i + 1] not in ENDING_TAGS:
            continue
        for form in list(out):
            if "이이" in form:
                out.add(form.replace("이이", "이", 1))
    return out


def ji_anh(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """-지 않- may contract to -잖- (한글 맞춤법 제39항).

    Both realizations are attested: of the seven 지(EC)+않(VX) eojeols in the
    corpus, four are written 지않 and two 잖.
    """
    parts, tags = _forms_and_tags(morphemes)
    if not any(
        parts[i] == "지" and tags[i] == "EC" and parts[i + 1] == "않" and tags[i + 1] == "VX"
        for i in range(len(parts) - 1)
    ):
        return forms
    out = set(forms)
    for form in forms:
        if "지않" in form:
            out.add(form.replace("지않", "잖", 1))
    return out


def lexicalized(forms: Set[str]) -> Set[str]:
    """Contractions the dictionary lists but no rule derives.

    어찌+하+여서 realizes as 어찌하여서 or 어찌해서, and 어째서 is neither — the
    dictionary glosses it as "'어찌하여서'가 줄어든 말". Matched on the whole
    eojeol minus trailing punctuation, so a table entry cannot fire inside an
    unrelated word.
    """
    from .lexicon import lexical_contractions

    table = lexical_contractions()
    out = set(forms)
    for form in forms:
        core = form.rstrip(TRAILING_PUNCT)
        short = table.get(core)
        if short:
            out.add(short + form[len(core) :])
    return out


def ha_yeo(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """하 + 아/었 realizes as 하여/하였 or 해/했, never as the concatenation.

    사용+하+아 is written 사용하여 or 사용해; 사용하아 is not a form. Both are
    standard, and nothing in the morpheme sequence says which a writer used.
    """
    parts, tags = _forms_and_tags(morphemes)
    # A 여/였 ending only ever attaches to a 하 stem, so for those the string
    # alone is decisive and a mistagged stem (더하/MAG + 여) still counts.
    if not any(
        parts[i].endswith("하")
        and tags[i + 1] in ENDING_TAGS
        and (
            parts[i + 1][:1] in {"여", "였"}
            or (
                tags[i] in {"XSV", "XSA", "VV", "VA", "VX"}
                and parts[i + 1][:1] in {"아", "어", "았", "었"}
            )
        )
        for i in range(len(parts) - 1)
    ):
        return forms
    swaps = (("하였", "했"), ("하여", "해"))
    out = set(forms)
    for form in forms:
        for long, short in swaps:
            if long in form:
                out.add(form.replace(long, short, 1))
            elif short in form:
                out.add(form.replace(short, long, 1))
    return out


# Vowel pairs that may fuse into one syllable across a stem/ending boundary.
SEMIVOWEL_FUSIONS = {
    ("ㅗ", "ㅏ"): "ㅘ",
    ("ㅜ", "ㅓ"): "ㅝ",
    ("ㅣ", "ㅓ"): "ㅕ",
    ("ㅚ", "ㅓ"): "ㅙ",
    # ㅐ/ㅔ stems absorb a following 어/었 (나타내+었 ~ 나타냈, 세+었 ~ 셌);
    # the corpus contracts 316:9 but keeps the uncontracted form too.
    ("ㅐ", "ㅓ"): "ㅐ",
    ("ㅔ", "ㅓ"): "ㅔ",
}


def semivowel(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """A stem-final vowel may fuse with an 아/어 ending, or stay apart.

    보+았+다 is written 보았다 or 봤다, 배우+었 as 배우었 or 배웠. Both are
    standard; the morpheme sequence does not say which.
    """
    parts, tags = _forms_and_tags(morphemes)
    pairs: List[Tuple[str, str]] = []
    for i in range(len(parts) - 1):
        if tags[i] not in STEM_TAGS:
            continue
        # 어지(VX) is the -어지다 auxiliary annotated as one token; its 어 is
        # the same merge site as a bare 어 ending (이루+어지 ~ 이뤄지).
        if tags[i + 1] not in ENDING_TAGS and not (
            tags[i + 1] == "VX" and parts[i + 1].startswith("어")
        ):
            continue
        stem, ending = parts[i], parts[i + 1]
        if not stem or not ending:
            continue
        s_cho, s_jung, s_jong = decompose(stem[-1])
        e_cho, e_jung, e_jong = decompose(ending[0])
        if not s_cho or s_jong != " " or e_cho != "ㅇ":
            continue
        # 오다 and its compounds always fuse: the dictionary conjugates 오다
        # 와 and 나오다 나와, against 보다 보아(봐), so 오아 is never written.
        if stem[-1] == "오":
            continue
        # A registered compound keeps its linking vowel (피어나다, not 펴나다).
        if _is_preserved_compound(parts, tags, i):
            continue
        fused_jung = SEMIVOWEL_FUSIONS.get((s_jung, e_jung))
        if not fused_jung:
            continue
        apart = stem[-1] + ending[0]
        together = compose(s_cho, fused_jung, e_jong)
        pairs.append((apart, together))
    if not pairs:
        return forms
    out = set(forms)
    for apart, together in pairs:
        for form in list(out):
            if apart in form:
                out.add(form.replace(apart, together, 1))
            elif together in form:
                out.add(form.replace(together, apart, 1))
    return out


def copula_i_drop(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """After a vowel-final host the copula may drop before an ending.

    문제+이+고 is written 문제이고 or 문제고. Generated by re-realizing without
    the 이 morpheme, so the ending attaches the way the rules say it should.
    """
    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    for i in range(len(parts) - 2):
        if parts[i + 1] != "이" or tags[i + 1] not in {"VCP", "VCN"}:
            continue
        # 야말로 (JX) is the auxiliary particle 이야말로; after a vowel-final
        # host the copula drops (어머니야말로) just as before an ending.
        following_is_ending = tags[i + 2] in ENDING_TAGS or (
            tags[i + 2] == "JX" and parts[i + 2].startswith("야말로")
        )
        if not following_is_ending or not parts[i]:
            continue
        # Not before 에요/어요: there the copula fuses rather than drops
        # (최고+이+에요 -> 최고예요), and a bare drop would spell 최고에요.
        if parts[i + 2].startswith(("에요", "어요")):
            continue
        host = parts[i]
        # An anonymization token hides the coda, so neither dropping nor keeping
        # the copula can be ruled out; offer the dropped form. The token may be
        # one morpheme (<name1>) or split into < + name + 1 + > (host is >).
        is_anon = (host.startswith("<") and host.endswith(">")) or (
            host == ">" and any(p == "<" for p in parts[:i])
        )
        if is_anon:
            pass
        else:
            cho, _jung, jong = decompose(host[-1])
            if not cho or jong != " ":
                continue
        realized = realize(_rebuild(parts[: i + 1] + parts[i + 2 :], tags[: i + 1] + tags[i + 2 :]))
        if realized:
            out.add(realized)
    return out


PRONOUN_GENITIVE = {"나": "내", "저": "제", "너": "네"}
PRONOUN_DATIVE = {"나": "내게", "너": "네게"}


def particle_shorts(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Noun-plus-particle pairs with a lexicalized short form.

      것(NNB) + 이(JKS/JKC)      것이 ~ 게
      이/그/저것(NP) + 이(JKS/JKC) 이것이 ~ 이게
      나/저/너 + 의(JKG)          나의 ~ 내
      나/너 + 에게(JKB)       나에게 ~ 내게
      무엇 + ㄹ/을(JKO)       무엇을 ~ 무얼 ~ 뭘

    Both members are standard, and the morpheme sequence does not say which a
    writer used.
    """
    parts, tags = _forms_and_tags(morphemes)
    groups: List[Tuple[str, ...]] = []
    for i in range(len(parts) - 1):
        left, right = parts[i], parts[i + 1]
        l_tag, r_tag = tags[i], tags[i + 1]
        if left == "것" and l_tag in {"NNB", "NNG"} and right == "이" and r_tag in {"JKS", "JKC"}:
            groups.append(("것이", "게"))
        elif left in {"것", "거"} and l_tag in {"NNB", "NNG"} and right == "은" and r_tag == "JX":
            groups.append((left + "은", "건"))
        elif left in {"것", "거"} and l_tag in {"NNB", "NNG"} and right == "을" and r_tag == "JKO":
            groups.append((left + "을", "걸"))
        elif left in {"이것", "그것", "저것"} and l_tag == "NP" and right == "이" and r_tag in {"JKS", "JKC"}:
            groups.append((left + "이", left[0] + "게"))
        elif l_tag == "NP" and r_tag == "JKG" and right == "의" and left in PRONOUN_GENITIVE:
            groups.append((left + "의", PRONOUN_GENITIVE[left]))
        elif l_tag == "NP" and r_tag == "JKB" and right == "에게" and left in PRONOUN_DATIVE:
            groups.append((left + "에게", PRONOUN_DATIVE[left]))
        elif left == "무엇" and l_tag == "NP" and right in {"ㄹ", "을"} and r_tag == "JKO":
            groups.append(("무엇을", "무얼", "뭘"))
        elif left == "무엇" and l_tag == "NP" and right in {"으로", "로"} and r_tag == "JKB":
            groups.append(("무엇으로", "뭘로"))
        elif left in {"이것", "그것", "저것"} and l_tag == "NP" and right in {"으로", "로"} and r_tag == "JKB":
            groups.append((left + "으로", left[0] + "걸로"))
        elif left == "무엇" and l_tag == "NP" and right == "이" and r_tag in {"VCP", "VCN"} \
                and i + 2 < len(parts) and parts[i + 2].startswith("ㄹ까"):
            groups.append(("무엇일", "뭘"))
        elif l_tag == "JKB" and right == "는" and r_tag == "JX" and left and "가" <= left[-1] <= "힣":
            # 는 cliticizes onto a vowel-final particle as a ㄴ coda: 에는~엔
            # (사전 등재 준말), 에서는~에선, 보다는~보단. Corpus keeps the full
            # form in the vast majority (에+는 700:1), so this is variant-only.
            cho, jung, jong = decompose(left[-1])
            if cho and jong == " ":
                groups.append((left + "는", left[:-1] + compose(cho, jung, "ㄴ")))
    if not groups:
        return forms
    out = set(forms)
    for group in groups:
        for form in list(out):
            for member in group:
                if member not in form:
                    continue
                for other in group:
                    if other != member:
                        out.add(form.replace(member, other, 1))
                break
    return out


def ryeo_ha_drop(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """'-려(고) 하다' may drop the 하: 바꾸려 하다 ~ 바꾸려다.

    '-려다(가)' is the registered 준말 of '-려고 하다가'. The corpus writes both
    (납치하려했던 keeps the 하, 바꾸려다 drops it), so both are legal. Realized
    by removing the 하 morpheme, and only before a 다-initial ending — the 준말
    exists as -려다/-려다가, not before arbitrary endings.
    """
    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    for i in range(len(parts) - 2):
        if parts[i] not in {"려", "으려", "려고"} or tags[i] != "EC":
            continue
        if parts[i + 1] != "하" or tags[i + 1] not in {"VV", "VX"}:
            continue
        if not parts[i + 2].startswith("다") or tags[i + 2] not in {"EC", "EF"}:
            continue
        realized = realize(_rebuild(parts[: i + 1] + parts[i + 2 :], tags[: i + 1] + tags[i + 2 :]))
        if realized:
            out.add(realized)
    return out


def copula_i_eot(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """이(VCP)+었 after a symbol, digit or eojeol-initially: 였 ~ 이었 are both written.

    The corpus splits 11/8 after symbols (2.9%였지만 vs 일부'이었던) and 16/7
    eojeol-initially (였습니다 vs 이었습니다). After a Hangul host the choice is
    phonological, not free — vowel-final hosts merge, coda-final ones cannot —
    so those are left to the engine.
    """
    parts, tags = _forms_and_tags(morphemes)
    sites = []
    for i in range(len(parts) - 1):
        if parts[i] != "이" or tags[i] != "VCP":
            continue
        if not parts[i + 1].startswith("었"):
            continue
        if i == 0:
            sites.append(True)
            continue
        prev = parts[i - 1][-1] if parts[i - 1] else ""
        cho, v, _j = decompose(prev) if prev else ("", "", "")
        if not cho:  # symbol or digit host
            sites.append(True)
    if not sites:
        return forms
    out = set(forms)
    for form in forms:
        if "이었" in form:
            out.add(form.replace("이었", "였", 1))
        elif "였" in form:
            out.add(form.replace("였", "이었", 1))
    return out


NOUN_TAGS = frozenset({"NNG", "NNP", "NR", "XR"})


_ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅈ": "ㅊ", "ㅂ": "ㅍ"}
_HA_ENDING_HEADS = ("기", "게", "건대", "도록", "지", "고자", "다")


def ha_aspirate(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """한글 맞춤법 제40항: 어간 끝음절 하 축약.

    울림소리(모음·ㄴ·ㄹ·ㅁ·ㅇ) 뒤에서는 ㅏ가 줄고 ㅎ이 다음 첫소리와 어울려
    거센소리가 된다 (고발하기로 ~ 고발키로, 간편하게 ~ 간편케, 기여하고자 ~
    기여코자). 안울림소리(ㄱ·ㄷ·ㅂ·ㅅ) 받침 뒤에서는 하가 아주 준다
    (생각하건대 ~ 생각건대, 짐작하게 ~ 짐작게). Both are standard, so both stay
    in the set; the aspirated form after an obstruent (짐작케) is not generated
    because the 규정 does not license it.
    """
    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    for i in range(1, len(parts) - 1):
        if parts[i] != "하" or tags[i] not in {"XSV", "XSA", "VV", "VX"}:
            continue
        if tags[i + 1] not in ENDING_TAGS:
            continue
        left, right = parts[i - 1], parts[i + 1]
        if not left or not right or not right.startswith(_HA_ENDING_HEADS):
            continue
        r_cho, r_jung, r_jong = decompose(right[0])
        l_cho, _l_v, l_jong = decompose(left[-1])
        if not l_cho:
            continue
        if l_jong in {" ", "ㄴ", "ㄹ", "ㅁ", "ㅇ"} and r_cho in _ASPIRATE:
            short = compose(_ASPIRATE[r_cho], r_jung, r_jong) + right[1:]
        elif l_jong in {"ㄱ", "ㄷ", "ㅂ", "ㅅ"}:
            short = right
        else:
            continue
        pattern = left + "하" + right
        for form in list(out):
            if pattern in form:
                out.add(form.replace(pattern, left + short, 1))
    return out


def compound_doublet(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Every dictionary-registered spelling of a decomposed compound predicate.

    들+어+내 is shared by 들어내다 (take out) and 드러내다 (reveal). The
    morphemes cannot say which the writer meant, so
    every candidate spelling that is a headword is legal. Candidates are
    realized by substituting the spelling for the stem+vowel morphemes and
    re-realizing, so ending mergers (내+ㄴ -> 낸) come out right.
    """
    from .rules.realize import _compound_lexicon

    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    n = len(parts)
    for i in range(n - 2):
        stem, eo, nxt = parts[i], parts[i + 1], parts[i + 2]
        if tags[i] not in {"VV", "VA"} or tags[i + 1] != "EC" or tags[i + 2] not in {"VX", "VV"}:
            continue
        table, _bonmal = _compound_lexicon()
        entries = table.get((stem, eo, nxt))
        if not entries:
            continue
        candidates = {spelling for spelling, _kind in entries}
        if len(candidates) < 2:
            continue
        for spelling in candidates:
            swapped = _rebuild(
                parts[:i] + [spelling] + parts[i + 2 :],
                tags[:i] + [tags[i]] + tags[i + 2 :],
            )
            realized = realize(swapped)
            if realized:
                out.add(realized)
    return out


def initial_ieyo(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Eojeol-initial copula + 에요: 이에요 ~ 예요 are both written.

    The host is in the previous eojeol, so nothing here decides the merge; the
    corpus writes both (cf. eojeol-initial 이었 ~ 였 in `copula_i_eot`).
    """
    parts, tags = _forms_and_tags(morphemes)
    if len(parts) < 2 or parts[0] != "이" or tags[0] != "VCP" or not parts[1].startswith("에요"):
        return forms
    out = set(forms)
    for form in forms:
        if form.startswith("이에요"):
            out.add("예요" + form[len("이에요"):])
        elif form.startswith("예요"):
            out.add("이에요" + form[len("예요"):])
    return out


def _opens_compound(parts: List[str], tags: List[str], j: int, stem: str) -> bool:
    """stem + 아/어(EC) + 용언 at j is a registered compound run (깨+어+나)."""
    from .rules.realize import _compound_lexicon

    if j + 2 >= len(parts) or tags[j + 1] != "EC" or tags[j + 2] not in {"VV", "VX"}:
        return False
    table, _bonmal = _compound_lexicon()
    return (stem, parts[j + 1], parts[j + 2]) in table


def predicate_junmal(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """A registered 본말/준말 predicate whose contraction rewrites the stem.

    재미있다 is written 재밌다 (its 준말), 더디어지다 더뎌지다. Which predicates
    contract is lexical, so the pair comes from `lexicon.bonmal_junmal`. Unlike
    the 어-linked pairs (내어놓다/내놓다), the stem itself changes, so the site is
    the stem morpheme, and the swap is a substring rewrite of the realized form
    (재미있+게 -> 재밌게). Applied both ways, since either stem may be annotated.
    """
    from .lexicon import junmal_stem_swaps, stem_doublets

    swaps = junmal_stem_swaps()
    doublets = stem_doublets()
    parts, tags = _forms_and_tags(morphemes)
    out = set(forms)
    left_ok = NOUN_TAGS | {"NP", "XPN"}
    n = len(parts)
    for j in range(n):
        if tags[j] not in STEM_TAGS:
            continue
        # The 본말 stem may be one token (재미있/VA) or split over a noun and the
        # stem (재미/NNG + 있/VA), so extend left over nouns to rebuild it.
        base = ""
        for i in range(j, -1, -1):
            if i < j and tags[i] not in left_ok:
                break
            base = parts[i] + base
            dst = swaps.get(base)
            if dst:
                # An ambiguous stem's junmal pair belongs to one reading only:
                # 거두다 is the 본말 of 걷다04 (收, regular), not of 걷다02
                # (步). Only swap when the anchor realizes the stem intact —
                # 걷었다 licenses 거두었다, 걸어 does not license 거둬.
                from .lexicon import readings_for
                if len(readings_for(base, tags[j])) > 1 and not any(
                    base in f for f in forms
                ):
                    continue
                # A stem opening a registered compound is spelled by that
                # headword: 깨+어+나 is 깨어나다, and the stem's own pair
                # (깨다~까이다) would make 까이어나다, which is not a word.
                if _opens_compound(parts, tags, j, base) and not _opens_compound(parts, tags, j, dst):
                    continue
                swapped = _rebuild(
                    parts[:i] + [dst] + parts[j + 1 :],
                    tags[:i] + [tags[j]] + tags[j + 1 :],
                )
                # The other way round: the pair belongs to one reading of an
                # ambiguous 준말 stem (거두다 ~ 걷다04 收, not 걷다02 步), and the
                # morphemes do not name it. Rewrite only the stem's spelling and
                # keep the result if one of the stem's readings realizes it:
                # 거두었다 -> 걷었다, never 걸었다; 일어 -> 이르어 is no form at all.
                dst_readings = readings_for(dst, tags[j])
                if len(dst_readings) > 1:
                    legal = {realize_as(swapped, r["realization_class"]) for r in dst_readings}
                    for form in list(out):
                        if base in form and form.replace(base, dst, 1) in legal:
                            out.add(form.replace(base, dst, 1))
                    continue
                # A ㅂ-doublet (여쭙~여쭈, 뵙~뵈) conjugates differently before
                # a vowel, so a substring rewrite would fabricate illegal
                # inflections (여쭙어봤다); those pairs re-realize only. The
                # 본말/준말 pairs keep the substring path.
                if doublets.get(base) != dst:
                    for form in list(out):
                        if base in form:
                            out.add(form.replace(base, dst, 1))
                realized = realize(swapped)
                if realized:
                    out.add(realized)
    return out


def sait_siot(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """The 사이시옷 spelling of a compound noun, when the dictionary lists it.

    담배(NNG)+불(NNG) is written both 담배불 and the standard 담뱃불; the corpus
    goes both ways, so both are legal. The rules cannot derive it — 담뱃불 takes
    사이시옷 but 머리말 does not — so the site is a run of two or more noun
    morphemes whose plain concatenation is a registered base in
    `lexicon.sait_siot`.

    Only a real split counts. A compound annotated as one token whose form is not
    itself a headword (이마살 for 이맛살) is a defective analysis, not a 사이시옷
    site; deriving the gold from it would paper over the annotation, so a single
    morpheme is left alone.
    """
    from .lexicon import sait_siot as sait_table

    parts, tags = _forms_and_tags(morphemes)
    table = sait_table()
    out = set(forms)
    n = len(parts)
    for i in range(n):
        if tags[i] not in NOUN_TAGS:
            continue
        base = parts[i]
        for j in range(i + 1, n):
            if tags[j] not in NOUN_TAGS:
                break
            base += parts[j]
            sait = table.get(base)
            if sait:
                for form in list(out):
                    if base in form:
                        out.add(form.replace(base, sait, 1))
    return out


def expand(forms: Set[str], morphemes: Sequence[Morpheme]) -> Set[str]:
    """Every relation, in the order they compose."""
    forms = ha_yeo(forms, morphemes)
    forms = semivowel(forms, morphemes)
    forms = copula_i_drop(forms, morphemes)
    forms = copula_i_eot(forms, morphemes)
    forms = particle_shorts(forms, morphemes)
    forms = geot_geo(forms, morphemes)
    forms = teo_ida(forms, morphemes)
    forms = copula_drop_before_si(forms, morphemes)
    forms = eo_drop(forms, morphemes)
    forms = ji_anh(forms, morphemes)
    forms = ending_contractions(forms, morphemes)
    forms = ending_shorts(forms, morphemes)
    forms = copula_i_haplology(forms, morphemes)
    forms = ha_aspirate(forms, morphemes)
    forms = compound_doublet(forms, morphemes)
    forms = ryeo_ha_drop(forms, morphemes)
    forms = initial_ieyo(forms, morphemes)
    forms = predicate_junmal(forms, morphemes)
    forms = sait_siot(forms, morphemes)
    forms = lexicalized(forms)
    return forms


def alternatives(morphemes: Sequence[Morpheme], surface: str) -> Tuple[str, ...]:
    """Legal realizations other than `surface`, ordered for display."""
    seeds = {surface} if surface else set()
    seeds |= bonmal_pair(morphemes)
    out = expand(seeds, morphemes)
    return tuple(sorted(form for form in out if form and form != surface))
