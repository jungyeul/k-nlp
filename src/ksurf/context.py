"""Extract disambiguation context from a sentence in morpheme form.

The disambiguator needs, for a target eojeol, the material around it that
points to one reading:

- arguments: noun heads with their case particles (땅+에), quotative markers,
  and the predicate that continues the target across the eojeol boundary
  (행복함이 묻어 | 나왔다 -> V2 나오);
- sentence cues, consulted only when the arguments say nothing: the verb a
  serial connective leads to (걸어서 | 갔다), time and place expressions
  (5분, 역까지), the sentence's content predicate, and the other nouns of the
  sentence.

The extractor works on the same (cmor, cpos) eojeol representation the library
takes as input. The time/place cues are matched on the realized surface of
the neighbouring eojeols.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .types import Argument, Morpheme

CASE_OF_PARTICLE = {
    "을": "ACC", "를": "ACC", "ㄹ": "ACC",
    "이": "NOM", "가": "NOM",
    "에게": "DAT", "께": "DAT", "한테": "DAT", "더러": "DAT",
    "에": "LOC", "에서": "SRC",
    "으로": "INS", "로": "INS",
    "보다": "CMP",
    "에게서": "SRC",
}
NOUN_TAGS = {"NNG", "NNP", "NNB", "NP", "NR", "SN", "ETN"}
QUOT_ENDINGS = {"냐고", "느냐고", "으냐고", "다고", "라고", "자고", "ㄴ지", "는지", "ㄹ지"}
QUOT_ADNOMINALS = {"느냐는", "냐는", "으냐는"}  # 만족하느냐는 물음
# A topic/additive particle leaves the case open but still marks the noun as a
# participant (선생님도 … 걸어요).
CASELESS_JX = {"도", "은", "는", "만"}
FOCUS_JX = CASELESS_JX | {"라도", "이라도", "조차", "마저", "까지", "부터"}
# These following heads introduce temporal/circumstantial adjuncts. They are
# not themselves selected arguments of the preceding adnominal predicate.
ADJUNCT_HEADS = {"때", "경우", "동안", "무렵", "순간", "사이", "뒤", "후", "전"}
CLAUSE_ENDINGS = {"면", "으면", "지만", "니까", "으니까", "는데", "더니", "다가", "자마자"}
# '-에' heading a compound postposition (이 점에 대해) is no location. Before
# adverbial 대해/관해 it names the topic, a frame slot of its own (…에 대하여
# 묻다); otherwise (에 대한, 에 의해) it is no argument.
COMPOUND_POSTPOSITION = {"대하", "관하", "의하", "따르", "비하"}
TOPIC_POSTPOSITION = {"대하", "관하"}

FILL = {"IC", "SF", "SP", "SS", "SE", "SO", "SW", "SH", "SL", "SN"}
PUNCT = {"SF", "SP", "SS", "SE", "SO", "SW"}
# Material a following verb may sit behind (걸어서 | 학교에 | 갔다).
# KLUE splits MM into MMA/MMD/MMN.
SKIP_TO_VERB = {"NNG", "NNP", "NNB", "NP", "NR", "SN", "MAG", "MAJ", "MM", "MMA", "MMD", "MMN", "XPN"}
NOMLIKE = SKIP_TO_VERB | {"SL", "SW", "SH"}
# A following verb continues the target's action only after a serial connective
# (걸어서 가다); after -아야/-으면/-어도 it belongs to the next clause
# (가는 말이 고와야 | 오는 말이 곱다).
SERIAL = {"어", "아", "어서", "아서"}
# Auxiliaries decide a sense only inside the eojeol (물어보다); found in a later
# eojeol they are mostly modal (이동할 수 있는 -> 있).
AUX_ANY = {"있", "없", "보", "주", "지"}
# The main predicate tells the sense only when it has content (피곤하다); modal
# and light predicates (가능하다, 있다, 되다) say nothing about which 걷다 it was.
LIGHT_PRED = {"가능", "있", "없", "되", "하", "싶", "같", "필요", "좋", "괜찮", "아니", "이", "않", "못", "적당", "편하", "편리"}

ARGUMENT_WINDOW = 6

# ---- surface cues ----------------------------------------------------------------
TIME = re.compile(r"(\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|십|이십|삼십|사십|오십|몇)\s?(분|시간|초|주일|개월|년)(?![가-힣]*(?:를|을))")
BODY = {"무릎", "발목", "팔꿈치", "어깨", "허벅지", "종아리", "손목", "팔", "다리", "허리", "가슴", "목", "정강이", "발", "손", "얼굴", "머리"}
POSITIONAL = {"위", "아래", "밑", "끝", "앞", "뒤", "옆", "안", "밖", "속", "쪽", "근처", "부근"}
TIMEWORD = {"주", "오전", "오후", "때", "전", "후", "내일", "오늘", "어제", "저녁", "아침", "밤", "새벽", "날", "마감", "지금", "언제",
            "점심", "주말", "연말", "방학", "퇴근", "출근", "수업", "회의", "시간", "동안", "중", "사이", "이번", "다음"}
_PLACE = re.compile(r"^(.+?)(까지|에서)(?:는|도|만|요)?[.,!?…'\"”’)]*$")


def surface_cues(tokens: Sequence[str], skip: Optional[int] = None) -> Set[str]:
    """Time and place cues in a sentence given as surface eojeols.

    `time` is a duration (5분, 십 분, 두 시간); `place+까지` / `place+에서` is a
    place noun with that particle, leaving out body parts (무릎까지 걷어 올리다),
    positions and time words. The eojeol at `skip` (the target) is not a place.
    """
    cues = set()
    for i, tok in enumerate(tokens):
        if i == skip:
            continue
        m = _PLACE.match(tok)
        if not m:
            continue
        noun = re.sub(r"[^\w가-힣]", "", m.group(1))
        if noun in POSITIONAL and i > 0:
            noun = re.sub(r"[^\w가-힣]", "", tokens[i - 1])
        if (not noun or noun in BODY or noun in POSITIONAL or noun in TIMEWORD or re.match(r"^\d", noun)
                or re.search(r"(주|주말|월|년|말|날|때)$", noun)):
            continue
        cues.add("place+" + m.group(2))
    if TIME.search(" ".join(tokens)):
        cues.add("time")
    return cues


# ---- arguments -----------------------------------------------------------------
def _parse_eojeol(cmor: str, cpos: str) -> Tuple[Morpheme, ...]:
    forms = [p for p in cmor.split("+") if p != ""]
    tags = [p for p in cpos.split("+") if p != ""]
    if len(forms) != len(tags):
        return ()
    return tuple(Morpheme(f, t) for f, t in zip(forms, tags))


def _body(morphs: Sequence[Morpheme]) -> List[Morpheme]:
    return [m for m in morphs if m.pos not in FILL]


def serial_end(morphs: Sequence[Morpheme]) -> Optional[Morpheme]:
    """The connective that ends the eojeol (걸어서, 걸어서는), or None."""
    body = _body(morphs)
    if not body:
        return None
    if body[-1].pos == "EC":
        return body[-1]
    if len(body) >= 2 and body[-1].pos == "JX" and body[-2].pos == "EC":
        return body[-2]
    return None


def _arguments(eojeols: Sequence[Tuple[Morpheme, ...]], target_idx: int, window: int, *, argument_selection: bool = False) -> Tuple[Argument, ...]:
    found: List[Tuple[int, Argument]] = []
    for i in range(max(0, target_idx - window), target_idx):
        morphs = eojeols[i]
        nxt = eojeols[i + 1] if i + 1 < len(eojeols) else ()
        before_cpp = bool(nxt) and nxt[0].pos == "VV" and nxt[0].form in COMPOUND_POSTPOSITION
        topic = before_cpp and nxt[0].form in TOPIC_POSTPOSITION and len(nxt) > 1 and nxt[1].pos == "EC"
        head, head_pos = None, None
        for k, m in enumerate(morphs):
            if argument_selection and m.pos == "ETN":
                if head is None:
                    from .engine import realize
                    head = realize(morphs[:k + 1])
                head_pos = "NNG"
            elif m.pos in NOUN_TAGS:
                head, head_pos = m.form, m.pos
            elif head and (m.pos.startswith("JK") or m.pos == "JX"):
                case = CASE_OF_PARTICLE.get(m.form)
                if case == "LOC" and before_cpp and k == len(morphs) - 1:
                    if topic:
                        found.append((i, Argument(head, "ABOUT")))
                elif case:
                    found.append((i, Argument(head, case)))
                elif (m.pos == "JX" and m.form in (FOCUS_JX if argument_selection else CASELESS_JX)
                      and head_pos in (("NNG", "NNP", "NNB", "NP", "NR") if argument_selection else ("NNG", "NNP"))):
                    found.append((i, Argument(head)))
                head = None
            if m.pos == "JKQ" or (m.pos in ("EC", "EF") and m.form in QUOT_ENDINGS) \
                    or (m.pos == "ETM" and m.form in QUOT_ADNOMINALS):
                found.append((i, Argument(m.form, "QUOT")))
            elif (argument_selection and m.pos in {"EC", "EF"}
                  and m.form.endswith(("냐", "느냐", "으냐", "ㄴ지", "는지", "ㄹ지", "을지"))
                  and (m.form.endswith("지") or any(x.pos == "JKO" for x in morphs[k + 1:]))):
                found.append((i, Argument(m.form, "QUOT")))
        # a bare noun right before the target (문 닫아서)
        if i == target_idx - 1 and len(morphs) == 1 and morphs[0].pos in ("NNG", "NNP"):
            found.append((i, Argument(morphs[0].form)))
    tgt = eojeols[target_idx]
    body = _body(tgt)
    # the noun an adnominal target modifies (걸을 | 때)
    if body and body[-1].pos == "ETM" and target_idx + 1 < len(eojeols):
        nxt = eojeols[target_idx + 1]
        if (nxt and nxt[0].pos in ("NNG", "NNP")
                and not (argument_selection and nxt[0].form in ADJUNCT_HEADS)):
            found.append((target_idx + 1, Argument(nxt[0].form)))
    out = [a for _, a in sorted(found, key=lambda p: p[0])]
    # continuation across the eojeol boundary: ... 묻+어 | 나오+았+다
    if len(tgt) >= 2 and tgt[-1].pos == "EC" and tgt[-1].form in ("어", "아") and target_idx + 1 < len(eojeols):
        nxt = eojeols[target_idx + 1]
        if nxt and nxt[0].pos in ("VV", "VX"):
            out.append(Argument(nxt[0].form, "V2"))
    return tuple(out)


def arguments_for(
    eojeols: Sequence[Tuple[str, str]],
    target_idx: int,
    window: int = ARGUMENT_WINDOW,
) -> Tuple[Argument, ...]:
    """Context arguments for the eojeol at target_idx.

    `eojeols` is the analyzed sentence: a sequence of (cmor, cpos) pairs like
    ("땅+에", "NNG+JKB"). Returns, in sentence order, noun (head, case) pairs
    from the preceding window (caseless for 도/은/는/만, for a bare noun right
    before the target and for the noun after an adnominal target), a QUOT
    marker when a quotative ending/particle precedes the target, and a V2 marker
    when the target ends in 어/아(EC) and the next eojeol starts with a
    predicate stem.
    """
    parsed = tuple(_parse_eojeol(c, p) for c, p in eojeols)
    return _arguments(parsed, target_idx, window)


@dataclass(frozen=True)
class Context:
    """A target eojeol inside its analyzed sentence.

    `surfaces` holds the realized surface of every eojeol (for the target, its
    default realization); the time/place cues are read off it.
    """

    eojeols: Tuple[Tuple[Morpheme, ...], ...]
    index: int
    surfaces: Tuple[str, ...]
    arguments: Tuple[Argument, ...]
    argument_selection: bool = False
    lexical_evidence: object = None

    @property
    def target(self) -> Tuple[Morpheme, ...]:
        return self.eojeols[self.index]


def context_for(
    eojeols: Sequence[Tuple[str, str]],
    target_idx: int,
    surfaces: Optional[Sequence[str]] = None,
    window: int = ARGUMENT_WINDOW,
) -> Context:
    """The sentence context of the eojeol at target_idx.

    `eojeols` is a sequence of (cmor, cpos) pairs as for `arguments_for`.
    A caller that already realized the sentence passes `surfaces` to save
    realizing the neighbours again.
    """
    from .engine import realize

    parsed = tuple(_parse_eojeol(c, p) for c, p in eojeols)
    if surfaces is None:
        surfaces = [realize(m) if m else "" for m in parsed]
    return Context(parsed, target_idx, tuple(surfaces), _arguments(parsed, target_idx, window))


def realization_context(eojeols, target_idx, surfaces=None, lexical_evidence=None):
    """Argument context for generation, independent of POS tagging windows.

    Retain the available clause rather than clipping it to two neighbors.
    Strong finite/conditional boundaries limit material from earlier clauses.
    The target's observed spelling is never needed.
    """
    from .engine import realize
    parsed = tuple(tuple(e) for e in eojeols)
    if not 0 <= target_idx < len(parsed):
        raise IndexError("target eojeol is outside the analyzed sentence")
    start = 0
    for j in range(target_idx - 1, -1, -1):
        body = _body(parsed[j])
        if not body:
            continue
        quoted = any(m.pos == "JKQ" or (m.pos in {"EC", "EF"} and m.form in QUOT_ENDINGS)
                     for m in body)
        final = body[-1]
        if not quoted and (final.pos == "EF" or (final.pos == "EC" and final.form in CLAUSE_ENDINGS)):
            start = j + 1
            break
    end = len(parsed)
    for j in range(target_idx + 1, len(parsed)):
        body = _body(parsed[j])
        if body and body[-1].pos == "EF":
            end = j + 1
            break
    local = parsed[start:end]
    index = target_idx - start
    if surfaces is None:
        visible = tuple(realize(m) if m else "" for m in local)
    else:
        visible = tuple(surfaces[start:end])
    args = _arguments(local, index, len(local), argument_selection=True)
    return Context(local, index, visible, args, True, lexical_evidence)


# ---- sentence cues ---------------------------------------------------------------
def _next_predicate(ctx: Context, limit: int, skip: Set[str]) -> Tuple[Morpheme, ...]:
    """The first eojeol after the target that starts with a verb, within `limit`
    eojeols and behind only `skip` material."""
    for step, i in enumerate(range(ctx.index + 1, len(ctx.eojeols))):
        if step >= limit:
            return ()
        ms = ctx.eojeols[i]
        if not ms:
            return ()
        if ms[0].pos in ("VV", "VX"):
            return ms
        if ms[0].pos not in skip:
            return ()
    return ()


def _joined_at(morphs: Sequence[Morpheme], i: int) -> Optional[str]:
    """Verb+어/아+verb at i, spelled as one stem (두르+어+보 -> 둘러보)."""
    from .engine import realize

    if (i + 2 < len(morphs) and morphs[i].pos in ("VV", "VX") and morphs[i + 1].pos == "EC"
            and morphs[i + 1].form in ("어", "아") and morphs[i + 2].pos in ("VV", "VX")):
        return realize([morphs[i], Morpheme(morphs[i + 1].form, "EC"), morphs[i + 2]]) or None
    return None


def following_verbs(ctx: Context, known) -> List[str]:
    """Verb stems that continue the target's action.

    Later verbs inside the eojeol (걸어+다니), and after a serial connective the
    first verb up to three eojeols on, behind nouns and adverbs (걸어서 | 학교에
    | 갔다). A compound verb is also given joined (둘러보); when the joined form
    is a dictionary predicate (`known`), it stands for the compound and its
    first verb is not looked up on its own.
    """
    m = ctx.target
    inside = [x.form for i, x in enumerate(m[1:], 1) if x.pos in ("VV", "VX") and m[i - 1].pos == "EC"]
    verbs = list(inside)
    ec = serial_end(m)
    if ec is not None and ec.form in SERIAL:
        nxt = _next_predicate(ctx, 3, SKIP_TO_VERB)
        if nxt:
            verbs.append(nxt[0].form)
    verbs = [v for v in verbs if v in inside or v not in AUX_ANY]
    joined, covered = [], set()
    for i in range(1, len(m)):
        j = _joined_at(m, i) if m[i - 1].pos == "EC" else None
        if j:
            joined.append(j)
            if known(j):
                covered.add(m[i].form)
    if verbs and ec is not None:
        nxt = _next_predicate(ctx, 3, SKIP_TO_VERB)
        j = _joined_at(nxt, 0) if nxt else None
        if j:
            joined.append(j)
            if known(j):
                covered.add(nxt[0].form)
    return joined + [v for v in verbs if v not in covered]


def list_verb(ctx: Context, known) -> List[str]:
    """The verb a serial connective leads to across a list of nouns
    (걸어서 | 구시가지와 신시가지 모두 | 갈 수 있다), joined when it is a compound
    (`known` as in `following_verbs`)."""
    ec = serial_end(ctx.target)
    if ec is None or ec.form not in SERIAL:
        return []
    verbs: List[str] = []
    for i in range(ctx.index + 1, min(len(ctx.eojeols), ctx.index + 10)):
        ms = ctx.eojeols[i]
        if not ms:
            break
        if ms[0].pos in ("VV", "VX"):
            if ms[0].form not in AUX_ANY:
                verbs = [ms[0].form]
            break
        if ms[0].pos not in NOMLIKE:
            break
    nxt = _next_predicate(ctx, 9, NOMLIKE)
    j = _joined_at(nxt, 0) if nxt else None
    if j and known(j):
        verbs = [v for v in verbs if v != nxt[0].form]
    return ([j] if j else []) + verbs


def content_predicate(ctx: Context) -> Optional[int]:
    """Index of the sentence-final predicate when it has content (피곤해요)."""
    if serial_end(ctx.target) is None:
        return None
    for i in range(ctx.index + 1, len(ctx.eojeols)):
        body = _body(ctx.eojeols[i])
        if body and body[-1].pos == "EF":
            if body[0].pos in ("VV", "VA") or (body[0].pos in ("NNG", "XR") and len(body) > 1 and body[1].pos in ("XSA", "XSV")):
                return i if body[0].form not in LIGHT_PRED else None
            return None
    return None


def predicate_lemma(morphs: Sequence[Morpheme]) -> str:
    """Citation form of an eojeol's predicate (피곤+하+아요 -> 피곤하다)."""
    body = _body(morphs)
    return body[0].form + ("하다" if body[0].pos in ("NNG", "XR") else "다")


def _noun_runs(morphs: Sequence[Morpheme], known) -> List[Tuple[str, Optional[str], Optional[Morpheme]]]:
    """(last noun, dictionary compound it ends, following morpheme) per noun run.

    An analyzer splits 대중교통 into 대중+교통; the run is looked up as the
    longest dictionary word it ends in (`known` tells), so the compound, not
    its last part, is what gets judged.
    """
    out, run = [], []
    for m in list(morphs) + [None]:
        if m is not None and m.pos in ("NNG", "NNP"):
            run.append(m.form)
            continue
        if run:
            joined = None
            if len(run) >= 2:
                joined = next(("".join(run[i:]) for i in range(len(run) - 1) if known("".join(run[i:]))), None)
            out.append((run[-1], joined, m))
        run = []
    return out


def _nominal_heads(ctx: Context) -> List[str]:
    """Predicate nominals (N이다) and comitatives (N과/와) anywhere in the
    sentence, nearest first; a noun+suffix run counts by its last noun."""
    found = []
    for k, e in enumerate(ctx.eojeols):
        if k == ctx.index:
            continue
        run: List[str] = []
        for m in e:
            if m.pos in ("NNG", "NNP"):
                run.append(m.form)
                continue
            if m.pos in ("XSN", "NNB") and run:
                continue
            if run and (m.pos == "VCP" or (m.pos.startswith("J") and m.form in ("과", "와"))):
                found.append((abs(k - ctx.index), k > ctx.index, run[-1]))
            run = []
    return [n for _, _, n in sorted(found)]


def noun_candidates(ctx: Context, arguments: Sequence[Argument], known) -> List[Tuple[str, Optional[str]]]:
    """Nouns whose judged sense may decide the target, in the order to try them.

    The arguments (nearest first), then predicate nominals and comitatives,
    then nouns without a particle in the six eojeols before the target. Each
    comes with the dictionary compound it ends when the analyzer split one.
    """
    compounds: Dict[str, str] = {}
    dist: Dict[str, int] = {}
    for k, e in enumerate(ctx.eojeols):
        if k == ctx.index:
            continue
        for head, joined, _ in _noun_runs(e, known):
            d = abs(k - ctx.index)
            if joined and (head not in dist or d < dist[head]):
                compounds[head], dist[head] = joined, d
    cands = [a.head for a in reversed(arguments) if a.case not in ("V2", "QUOT", "ABOUT")]
    if ctx.argument_selection:
        return [(n, compounds.get(n)) for n in cands]
    cands += _nominal_heads(ctx)
    for k in range(ctx.index - 1, max(-1, ctx.index - 7), -1):
        for head, _, nxt in reversed(_noun_runs(ctx.eojeols[k], known)):
            if nxt is None or nxt.pos in PUNCT:
                cands.append(head)
    return [(n, compounds.get(n)) for n in cands]
