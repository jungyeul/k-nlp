"""Native morphology inventories and their realization-rule categories."""

from functools import lru_cache
import re

KAIST = {
    "ncn":"NNG","ncpa":"NNG","ncps":"NNG","nq":"NNP","nbn":"NNB","nbu":"NNB",
    "npp":"NP","npd":"NP","nnc":"NR","nno":"NR","pvg":"VV","pvd":"VV","paa":"VA",
    "pad":"VA","px":"VX","jp":"VCP","ep":"EP","ef":"EF","ecs":"EC","ecx":"EC",
    "ecc":"EC","etm":"ETM","etn":"ETN","jcs":"JKS","jco":"JKO","jcc":"JKC",
    "jcm":"JKG","jca":"JKB","jct":"JKB","jcr":"JKQ","jcv":"JKV","jcj":"JC",
    "jxt":"JX","jxc":"JX","jxf":"JX","mmd":"MM","mma":"MM","mad":"MM",
    "mag":"MAG","maj":"MAJ","ii":"IC","xsv":"XSV","xsm":"XSA","xsa":"MAG",
    "xsn":"XSN","xp":"XPN","sf":"SF","sp":"SP","sl":"SS","sr":"SS","su":"SW","f":"SL",
}
PENN = {
    "NNC":"NNG","NPR":"NNP","NNX":"NNB","NPN":"NP","NNU":"NR","NFW":"SL",
    "VV":"VV","VJ":"VA","VX":"VX","CO":"VCP","EPF":"EP","EFN":"EF","ECS":"EC",
    "EAN":"ETM","ENM":"ETN","PCA":"JKS","PAN":"JKG","PAD":"JKB","PAU":"JX",
    "PCJ":"JC","DAN":"MM","ADV":"MAG","ADC":"MAJ","IJ":"IC","XSV":"XSV",
    "XSJ":"XSA","XSF":"XSN","XPF":"XPN","SFN":"SF","SCM":"SP","SLQ":"SS",
    "SRQ":"SS","SSY":"SW","LST":"NR",
}
SCHEMES = ("sejong","kaist","penn")
UPOS_SCHEMES = ("upos-kaist","upos-gsd")


def rule_tag(scheme, form, tag):
    if scheme=="sejong":
        return tag
    mapping = KAIST if scheme=="kaist" else PENN if scheme=="penn" else None
    if mapping is None or tag not in mapping:
        raise ValueError(f"unsupported {scheme} tag {tag!r} for {form!r}")
    if scheme=="penn":
        if tag=="PCA":
            return "JKO" if form in {"을","를","ㄹ"} else "JKS"
        if tag=="PAD" and form in {"고","라고","라"}:
            return "JKQ"
        if tag=="VJ" and form=="아니":
            return "VCN"
    if scheme=="kaist" and tag=="paa" and form=="아니":
        return "VCN"
    if mapping[tag]=="NR" and re.fullmatch(r"[0-9]+(?:[.,][0-9]+)*",form):
        return "SN"
    return mapping[tag]


def rule_analysis(scheme, analysis):
    return tuple((form,rule_tag(scheme,form,tag)) for form,tag in analysis)


@lru_cache(maxsize=65536)
def _realized_prefix(analysis):
    """Resolve the host's coda after earlier morphemes have combined."""
    from ksurf.engine import realize
    from ksurf.types import Morpheme
    return realize(tuple(Morpheme(form, tag) for form, tag in analysis))


def _past_allomorph(stem, previous_tag):
    """Penn stores representative past forms; select their grammatical allomorph.

    Most stems use 아 after ㅏ/ㅗ and 어 elsewhere. The vowel supplied by
    ㅂ-irregular 우, ㅡ deletion, and preceding prefinal endings matters too.
    하 is left to the forward engine's 하여/해 realization rules.
    """
    from ksurf.rules.jamo import decompose
    from ksurf.rules.realize import B_IRREGULAR_U_STEMS, B_REGULAR_EXCEPT_STEMS
    if stem.endswith("하") or previous_tag == "EP":
        return "었"
    if (any(stem.endswith(s) for s in B_IRREGULAR_U_STEMS)
            and not any(stem.endswith(s) for s in B_REGULAR_EXCEPT_STEMS)):
        return "었"
    vowels = [decompose(char)[1] for char in stem]
    if not vowels:
        return "었"
    vowel = vowels[-1]
    if vowel == "ㅡ" and decompose(stem[-1])[2] == " ":
        vowel = next((v for v in reversed(vowels[:-1]) if v and v != "ㅡ"), "ㅓ")
    return "았" if vowel in {"ㅏ", "ㅗ"} else "었"


def _bound_ending(form, tag, previous, previous_tag, host):
    """Expand a bound ending without discarding an existing stem/past coda."""
    from ksurf.rules.jamo import decompose
    from ksurf.rules.realize import H_IRREGULAR_STEMS
    if not host or not form:
        return form
    cho, vowel, coda = decompose(host[-1])
    if not cho or vowel in {"", " "}:
        return form
    # Existential descriptive predicates take the present adnominal 는.
    # This does not turn the verbal past adnominal ㄴ into present 는.
    if (tag == "ETM" and form.startswith("ㄴ") and previous_tag == "VA"
            and previous.endswith(("있", "없"))):
        return "는" + form[1:]
    irregular_h = coda == "ㅎ" and any(host.endswith(s) for s in H_IRREGULAR_STEMS)
    if coda != " " and coda != "ㄹ" and not irregular_h:
        if tag == "ETM" and form[0] in {"ㄴ", "ㄹ"}:
            return {"ㄴ": "은", "ㄹ": "을"}[form[0]] + form[1:]
        if tag == "ETN" and form.startswith("ㅁ"):
            return "음" + form[1:]
        if tag in {"EF", "EC"} and form.startswith("ㅂ"):
            return "습" + form[1:]
    return form


def realization_pairs(scheme, analysis):
    """Adapt native canonical forms for realization, retaining native analyses.

    These are forward-input allomorphs, not replacements in training data or
    returned analyses. Sejong's explicitly supplied forms are left unchanged.
    """
    if scheme == "sejong":
        return tuple(analysis)
    from ksurf.rules.jamo import decompose
    result = []
    predicates = {"VV", "VA", "VX", "VCP", "VCN", "XSV", "XSA", "EP"}
    for form, tag in analysis:
        if result and form:
            previous, previous_tag = result[-1]
            host = _realized_prefix(tuple(result))
            cho, vowel, coda = decompose(host[-1]) if host else ("", "", "")
            hangul_host = bool(cho) and vowel not in {"", " "}
            # Preserve the existing vowel-final fallback for non-Hangul hosts.
            # Their pronunciation needs a separate resource (e.g. KM as a unit).
            opened = coda in {"", " "}
            if scheme == "penn":
                # Particles attach to inflected expressions as well as nouns.
                # Across punctuation/parentheses the phonological host needs
                # additional analysis; retain the supplied allomorph there.
                if tag.startswith("J") and previous_tag not in {"SS", "SP", "SF", "SW", "SE", "SO"}:
                    if form in {"은", "는"}:
                        form = "는" if opened else "은"
                    elif form in {"을", "를"}:
                        form = "를" if opened else "을"
                    elif form in {"이", "가"} and tag in {"JKS", "JKC"}:
                        form = "가" if opened else "이"
                    elif form in {"과", "와"}:
                        form = "와" if opened else "과"
                    elif form in {"으로", "로"}:
                        form = "로" if opened or coda == "ㄹ" else "으로"
                elif previous_tag in predicates:
                    if tag == "EP" and form.startswith(("았", "었")):
                        form = _past_allomorph(previous, previous_tag) + form[1:]
                    elif tag == "ETM" and form in {"은", "을"} and opened:
                        form = "ㄴ" if form == "은" else "ㄹ"
                    elif tag == "EF" and form.startswith("는다") and opened:
                        form = "ㄴ다" + form[2:]
                    elif tag in {"EF", "EC"} and form.startswith("습니다") and opened:
                        form = "ㅂ니다" + form[3:]
                    elif tag.startswith("E") and len(form) > 1 and form.startswith("으"):
                        if opened or coda == "ㄹ":
                            form = form[1:]
            if previous_tag in predicates:
                form = _bound_ending(form, tag, previous, previous_tag, host)
        result.append((form, tag))
    return tuple(result)
