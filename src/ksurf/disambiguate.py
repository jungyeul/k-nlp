"""Argument-aware lexical disambiguation.

Some Korean predicates share a canonical form but belong to different
realization classes, so the surface cannot be derived from the morpheme
sequence alone:

    걷+어  ->  걸어  (걷다02 'walk',    ㄷ-irregular)
    걷+어  ->  걷어  (걷다03 'collect', regular)

The morpheme sequence and POS labels are identical. Following the analysis in
the companion paper, the decision runs

    argument evidence -> lexeme -> realization class -> surface

through these layers, strongest first:

    S1  compound continuation   걷+어+차 -> 걷어차다 (표준국어대사전 표제어; 없으면 용언 판정)
    S3  argument fillers        (KLUE/NIKL, only when mined with --ca-mode memorize)
    S2  frame signal            -에게/-냐고 -> 묻다03 (표준국어대사전 문형)
    C   sentence cues           걸어서 | 갔다, 5분, 역까지
    J   judged words            관광지 -> 걷다02, 피곤하다 -> 걷다02 (Gemma 판정)

Productive auxiliaries (보/주/지/있) make S1 unreliable on its own
(땅에 묻어 보았다 is 묻다02 despite 물어보다 being a headword), so for those
V2s the layer is consulted only after S3/S2 stay silent. A following verb
that is no headword goes by its judged sense, but only when no judged noun of
the sentence points to another class (행복함이 묻어 | 나왔다: 나오다 is judged
問, the nouns 사진 and 속 染/埋). S2 and the later
layers decide a realization class, not a sense: '-에' signals both 染 and 埋,
which realize alike (묻어). Nothing falls back to a corpus frequency; when no
layer separates the readings, the result is ambiguous and no reading is chosen.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence, Tuple

from . import lexicon
from .context import (
    Context,
    content_predicate,
    following_verbs,
    list_verb,
    noun_candidates,
    predicate_lemma,
    surface_cues,
)
from .engine import UnsupportedRealizationClass, realize_as
from .types import AMBIGUOUS, RESOLVED, Argument, Morpheme, Reading

AUX_DEFER = {"보", "주", "지", "있"}
# SRC (…에서) and NOM are adjunct/subject-prone: too weak for frame-signal
# reasoning, so they are left out here (S3 can still match their heads).
# ABOUT (이 점에 대해) is a frame signal only, never a filler noun.
FRAME_SIGNAL_CASES = {"DAT", "QUOT", "LOC", "ACC", "CMP", "ABOUT"}


def _candidate_readings(morphemes: Sequence[Morpheme]) -> Tuple[dict, ...]:
    if not morphemes:
        return ()
    stem = next((m for m in morphemes if m.pos not in {"SF", "SP", "SS", "SE", "SO", "SW"}), None)
    return lexicon.readings_for(stem.form, stem.pos) if stem else ()


def needs_context(morphemes):
    """Whether the supplied predicate has competing realization classes."""
    return len({e["realization_class"] for e in _candidate_readings(morphemes)}) > 1


def _surface_for(morphemes: Sequence[Morpheme], entry: dict) -> str:
    try:
        return realize_as(morphemes, entry["realization_class"])
    except UnsupportedRealizationClass:
        return ""


def _v2_of(morphemes: Sequence[Morpheme], arguments: Tuple[Argument, ...]) -> str | None:
    """Following predicate stem, in-eojeol (묻+어+나+는) or across the boundary."""
    for i in range(1, len(morphemes) - 1):
        if (
            morphemes[i].form in ("어", "아")
            and morphemes[i].pos == "EC"
            and morphemes[i + 1].pos in ("VV", "VX")
        ):
            return morphemes[i + 1].form
    for a in arguments:
        if a.case == "V2":
            return a.head
    return None


def analyze(
    morphemes: Sequence[Morpheme],
    arguments: Sequence[Argument] = (),
    context: Context | None = None,
) -> Tuple[str, Tuple[Reading, ...], Reading | None, str]:
    """Return (status, readings, chosen, explanation).

    `context` is the sentence the eojeol sits in (`ksurf.context.context_for`);
    without it only the arguments are consulted. `chosen` is None when the stem
    is ambiguous and the evidence does not separate the readings.
    """
    # A quotation mark is orthographic material, not the lexical stem.
    leading = 0
    while leading < len(morphemes) and morphemes[leading].pos in {"SF", "SP", "SS", "SE", "SO", "SW"}:
        leading += 1
    if leading and leading < len(morphemes):
        prefix = "".join(m.form for m in morphemes[:leading])
        status, readings, chosen, why = analyze(morphemes[leading:], arguments, context)
        def prefixed(reading):
            return Reading(reading.lexeme, reading.realization_class,
                           prefix + reading.surface if reading.surface else "", reading.provenance)
        return status, tuple(prefixed(r) for r in readings), prefixed(chosen) if chosen else None, why
    entries = _candidate_readings(morphemes)
    if not entries:
        return RESOLVED, (), None, ""

    def reading_of(entry: dict) -> Reading:
        return Reading(
            lexeme=entry["lexeme"],
            realization_class=entry["realization_class"],
            surface=_surface_for(morphemes, entry),
            provenance=entry["provenance"],
        )

    if len(entries) == 1:
        # The string is ambiguous in class but this POS pins one reading, so
        # there is nothing to disambiguate (굽다01 炙 VV vs 굽다02 曲 VA).
        entry = entries[0]
        reading = reading_of(entry)
        return RESOLVED, (reading,), reading, f"POS {morphemes[0].pos} resolves {entry['lexeme']} ({entry['gloss']})"

    args = tuple(arguments)
    readings = tuple(reading_of(e) for e in entries)
    by_entry = list(zip(entries, readings))
    stem = morphemes[0].form

    def resolved(entry, reading, why):
        return RESOLVED, readings, reading, why

    def class_reading(cands):
        """One reading standing for several of a class: the class is decided,
        the sense among them is not (걷어차다: 걷다01/걷다03/걷다04)."""
        r = cands[0][1]
        names = "/".join(e["lexeme"] for e, _ in cands)
        return Reading(lexeme=names, realization_class=r.realization_class, surface=r.surface, provenance=r.provenance)

    def of_class(cls, why):
        """Resolve to the readings of one class, or None if it has no surface here."""
        cands = [(e, r) for e, r in by_entry if e["realization_class"] == cls]
        if not cands or len({r.surface for _, r in cands}) != 1 or not cands[0][1].surface:
            return None
        chosen = class_reading(cands)
        return RESOLVED, readings, chosen, f"{why} supports {chosen.lexeme} ({cls})"

    noun_classes = None

    def continuation(v):
        """(class, source) of a following verb; a judged one only when the
        judged nouns of the sentence do not point elsewhere."""
        nonlocal noun_classes
        found = lexicon.continuation_class(stem, v)
        if context is not None and context.argument_selection:
            if v in AUX_DEFER or (found and found[1] != "headword"):
                return None
        if not found or found[1] == "headword":
            return found
        if noun_classes is None:
            noun_classes = set()
            for noun, compound in candidate_nouns():
                cls = lexicon.class_of(lexicon.judged_lexeme("noun", stem, compound or noun) or "")
                if cls and any(e["realization_class"] == cls for e, _ in by_entry):
                    noun_classes.add(cls)
        return found if noun_classes <= {found[0]} else None

    def candidate_nouns():
        if context is not None:
            return noun_candidates(context, args, lexicon.is_dictionary_noun)
        return [(a.head, None) for a in reversed(args) if a.case not in ("V2", "QUOT", "ABOUT")]

    # ---- S1: compound continuation ------------------------------------
    v2 = _v2_of(morphemes, args)
    s1 = None
    if v2:
        found = continuation(v2)
        if context is not None and context.argument_selection and v2 in AUX_DEFER:
            found = None  # Productive auxiliaries combine with both lexical readings.
        if found:
            s1 = of_class(found[0], f"continuation {stem}+{v2} ({found[1]})")
    if s1 and v2 not in AUX_DEFER and not (context is not None and context.argument_selection):
        return s1

    # ---- S3: argument fillers, nearest argument first -----------------
    # The argument closest to the predicate is the most reliable anchor
    # (다카다 씨를 수차례 찾아가 비법을 물었다: 비법 outranks the distant 씨).
    # A head that matches more than one reading is uninformative and skipped.
    # SRC (…에서) departure adjuncts occur with any motion predicate, so they
    # are no anchor for S3 either (집에서 학교까지 걸어서 vs 집에서 쌀을 걷다).
    noun_args = [a for a in args if a.case not in ("QUOT", "V2", "SRC", "ABOUT")]
    for a in reversed(noun_args):
        matched = []
        for e, r in by_entry:
            hits = lexicon.argument_matches(e["lexeme"], (a,))
            if hits:
                matched.append((sum(h.get("count", 1) for h in hits), e, r))
        if len(matched) == 1:
            _, e, r = matched[0]
            return resolved(e, r, f"argument {a.head} supports {e['lexeme']} ({e['gloss']})")
        if len(matched) > 1:
            matched.sort(reverse=True, key=lambda t: t[0])
            # readings that realize the same surface (걷다03/걷다04 are both
            # regular 收) make the tie harmless — the choice cannot change
            # the output
            if len({r.surface for _, _, r in matched}) == 1:
                _, e, r = matched[0]
                return resolved(e, r, f"argument {a.head} supports {e['lexeme']} ({e['gloss']})")
            # a head attested for several divergent readings still separates
            # them when the attestation is lopsided (집: 걸어가는 곳 vs 걷는 곳)
            if matched[1][0] > 0 and matched[0][0] / matched[1][0] >= 3:
                _, e, r = matched[0]
                return resolved(e, r, f"argument {a.head} supports {e['lexeme']} ({e['gloss']}, {matched[0][0]}:{matched[1][0]})")
            # otherwise this head is uninformative; try the next-nearest

    # ---- S2: frame signals, nearest argument first --------------------
    # 성교를 하기에 이르렀다: the LOC right next to the predicate outranks the
    # ACC further out, so signals are consulted in proximity order, not as a bag.
    # A signal decides when every reading that has it realizes alike.
    all_fs = {e["lexeme"]: lexicon.frame_signals().get(e["lexeme"], frozenset()) for e, _ in by_entry}
    for a in reversed(args):
        if a.case not in FRAME_SIGNAL_CASES:
            continue
        holders = [(e, r) for e, r in by_entry if a.case in all_fs[e["lexeme"]]]
        if holders and len({e["realization_class"] for e, _ in holders}) == 1:
            chosen = class_reading(holders)
            return RESOLVED, readings, chosen, f"frame signal {a.case} supports {chosen.lexeme} ({chosen.realization_class})"

    # Corpus argument evidence can supplement dictionary frames. It is fitted
    # only on the training split, never on the spelling of the current target.
    evidence = context.lexical_evidence if context is not None else None
    if evidence is not None:
        selected = evidence.argument_choice(stem, args)
        if selected:
            out = of_class(selected, "training argument evidence")
            if out:
                return out

    if (context is not None and context.argument_selection
            and (evidence is None or not evidence.has_argument_evidence(stem, args))):
        for noun, compound in candidate_nouns():
            word = compound or noun
            cls = lexicon.class_of(lexicon.judged_lexeme("noun", stem, word) or "")
            out = of_class(cls, f"argument head {word}") if cls else None
            if out:
                return out

    # ---- S1 deferred (auxiliary V2) -----------------------------------
    if s1:
        return s1

    # ---- C: sentence cues ---------------------------------------------
    # Two tiers: the following verb and time/place first, then the verb after
    # a noun list. Cues that disagree leave the eojeol undecided.
    if context is not None:
        cues = lexicon.context_cues()

        def first_tier():
            votes = defaultdict(list)
            for v in following_verbs(context, lexicon.is_dictionary_predicate):
                found = continuation(v)
                if found:
                    votes[found[0]].append(f"following verb {v} ({found[1]})")
            for cue in sorted(surface_cues(context.surfaces, context.index)):
                if (stem, cue) in cues:
                    votes[cues[(stem, cue)]].append(cue)
            return votes

        def second_tier():
            votes = defaultdict(list)
            for v in list_verb(context, lexicon.is_dictionary_predicate):
                found = continuation(v)
                if found:
                    votes[found[0]].append(f"verb {v} after a noun list ({found[1]})")
            return votes

        for tier in (first_tier, second_tier):
            votes = tier()
            if len(votes) > 1:
                why = " vs ".join(f"{cls}: {', '.join(ws)}" for cls, ws in votes.items())
                return AMBIGUOUS, readings, None, f"cues disagree ({why})"
            if votes:
                cls, why = next(iter(votes.items()))
                out = of_class(cls, "cue " + ", ".join(why))
                if out:
                    return out

    if evidence is not None:
        selected = evidence.choose(stem, args, context)
        if selected:
            out = of_class(selected, "training context probabilities")
            if out:
                return out

    # ---- J: judged words ----------------------------------------------
    # The nouns of the sentence, nearest first, each judged once for which
    # sense it goes with (or none); the first that names a sense decides.
    # Then the content predicate (피곤해요 -> 걷다02).
    for noun, compound in candidate_nouns():
        word = compound or noun
        cls = lexicon.class_of(lexicon.judged_lexeme("noun", stem, word) or "")
        out = of_class(cls, f"judged noun {word}") if cls else None
        if out:
            return out
    if context is not None and not context.argument_selection:
        k = content_predicate(context)
        if k is not None:
            lemma = predicate_lemma(context.eojeols[k])
            cls = lexicon.class_of(lexicon.judged_lexeme("predicate", stem, lemma) or "")
            out = of_class(cls, f"judged predicate {lemma}") if cls else None
            if out:
                return out

    return AMBIGUOUS, readings, None, "no evidence separates the readings"
