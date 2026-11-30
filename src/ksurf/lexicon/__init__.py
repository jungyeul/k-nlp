"""Lexical resources: the ambiguity inventory and the disambiguation evidence.

All are TSV so they can be reviewed and extended without touching code. The
inventory, the frames and the headword continuations come from 표준국어대사전,
and the noun/predicate judgments are AI-proposed (Gemma 4); all are built by
`scripts/build_semantic_resources.py`. The time/place cue rules are set by
hand (human-validated). No table carries corpus frequencies.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

from ..types import Argument, Reading

DATA_DIR = Path(__file__).resolve().parent / "data"
AMBIGUITY_TSV = DATA_DIR / "ambiguity_inventory.tsv"
BONMAL_JUNMAL_TSV = DATA_DIR / "bonmal_junmal.tsv"
CONTRACTIONS_TSV = DATA_DIR / "contractions.tsv"
PREDICATE_ARGUMENTS_TSV = DATA_DIR / "predicate_arguments.tsv"
SAIT_SIOT_TSV = DATA_DIR / "sait_siot.tsv"
COMPOUND_PREDICATES_TSV = DATA_DIR / "compound_predicates.tsv"
STEM_DOUBLETS_TSV = DATA_DIR / "stem_doublets.tsv"


@lru_cache(maxsize=1)
def ambiguity_inventory() -> Dict[Tuple[str, str], Tuple[dict, ...]]:
    """Readings keyed by (stem, POS).

    A stem is only in here when its readings differ in realization class —
    homonymy with inflectional divergence. Same-class homonyms are irrelevant
    to surface restoration and are left out. The split can be within one POS
    (묻다 問/埋 are both VV) or across POS (굽다 炙 is VV, 曲 is VA); in the
    latter case a key holds a single reading, and the POS alone resolves it.
    """
    by_key: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    with AMBIGUITY_TSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            by_key[(row["stem"], row["pos"])].append(
                {
                    "lexeme": row["lexeme"],
                    "sense": row["sense"],
                    "gloss": row["gloss"],
                    "realization_class": row["realization_class"],
                    "provenance": row["provenance"],
                }
            )
    return {k: tuple(v) for k, v in by_key.items()}


def readings_for(stem: str, pos: str) -> Tuple[dict, ...]:
    """Readings the (stem, POS) can take, or () when the string is unambiguous.

    A single reading here still carries information: it means the bare string is
    ambiguous in realization class (굽다 could be 炙 irregular or 曲 regular) but
    this POS pins one down, so the rules cannot key on the string alone.
    """
    return ambiguity_inventory().get((stem, pos), ())


PREDICATE_FRAMES_TSV = DATA_DIR / "predicate_frames.tsv"
COMPOUND_CONTINUATIONS_TSV = DATA_DIR / "compound_continuations.tsv"
CONTEXT_CUES_TSV = DATA_DIR / "context_cues.tsv"
NOUN_JUDGMENTS_TSV = DATA_DIR / "noun_judgments.tsv"
PREDICATE_JUDGMENTS_TSV = DATA_DIR / "predicate_judgments.tsv"


@lru_cache(maxsize=1)
def predicate_arguments() -> Dict[str, Tuple[dict, ...]]:
    """Argument fillers keyed by lexeme (걷다02 style ids). Mined from KLUE/NIKL
    for deployment only (`--ca-mode memorize`); empty in the evaluation build."""
    by_lexeme: Dict[str, List[dict]] = defaultdict(list)
    with PREDICATE_ARGUMENTS_TSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            by_lexeme[row["lexeme"]].append(
                {
                    "head": row["head"],
                    "case": row["case"],
                    "provenance": row["provenance"],
                    "count": int(row["count"] or 1),
                }
            )
    return {k: tuple(v) for k, v in by_lexeme.items()}


@lru_cache(maxsize=1)
def frame_signals() -> Dict[str, frozenset]:
    """Case-signal sets per lexeme, from the 표준국어대사전 문형 (【…에게 …을】)."""
    by_lexeme: Dict[str, set] = defaultdict(set)
    with PREDICATE_FRAMES_TSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for sig in row["signals"].split("+"):
                if sig:
                    by_lexeme[row["lexeme"]].add(sig)
    return {k: frozenset(v) for k, v in by_lexeme.items()}


@lru_cache(maxsize=1)
def compound_continuations() -> Dict[Tuple[str, str], str]:
    """(stem, following predicate stem) -> realization class, from the
    표준국어대사전 headwords that spell the pair (걷어차다). A pair spelled under
    two classes is dropped.
    """
    out: Dict[Tuple[str, str], str] = {}
    with COMPOUND_CONTINUATIONS_TSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (row["stem"], row["v2"])
            if key in out and out[key] != row["realization_class"]:
                out[key] = ""  # both sides attested: not decisive
            else:
                out.setdefault(key, row["realization_class"])
    return {k: v for k, v in out.items() if v}


def argument_matches(lexeme: str, arguments: Tuple[Argument, ...]) -> Tuple[dict, ...]:
    """Entries in the resource that the given arguments hit.

    An argument matches on the head. A case narrows it further when the caller
    supplies one; a caller that knows only the head still gets a match.
    """
    entries = predicate_arguments().get(lexeme, ())
    hits: List[dict] = []
    for entry in entries:
        for arg in arguments:
            if arg.head != entry["head"]:
                continue
            if arg.case and entry["case"] and arg.case != entry["case"]:
                continue
            hits.append(entry)
            break
    return tuple(hits)


@lru_cache(maxsize=1)
def context_cues() -> Dict[Tuple[str, str], str]:
    """(stem, cue) -> realization class, for cues consulted after the arguments.

    A cue is `time` (5분, 두 시간) or `place+까지` (역까지); the rules are set
    by hand.
    """
    out: Dict[Tuple[str, str], str] = {}
    with CONTEXT_CUES_TSV.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            out[(row["stem"], row["cue"])] = row["realization_class"]
    return out


@lru_cache(maxsize=2)
def _judgments(path: Path) -> Tuple[Tuple[str, ...], Dict[str, Tuple[str, ...]]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        reader = csv.reader(rows, delimiter="\t")
        stems = tuple(next(reader)[1:])
        return stems, {r[0]: tuple(r[1:]) for r in reader}


def judged_lexeme(kind: str, stem: str, word: str) -> str | None:
    """The sense Gemma judged `word` to point to for the ambiguous `stem`.

    `kind` is "noun" (표준국어대사전 nouns) or "predicate" (verbs and
    adjectives, as 피곤하다). Returns the lexeme (걷다02), "" when the word was
    judged unrelated to every sense, and None when it is not in the dictionary
    list at all.
    """
    path = NOUN_JUDGMENTS_TSV if kind == "noun" else PREDICATE_JUDGMENTS_TSV
    stems, table = _judgments(path)
    row = table.get(word)
    if row is None or stem not in stems:
        return None
    sense = row[stems.index(stem)]
    return f"{stem}다{sense}" if sense not in ("0", "?") else ""


def is_dictionary_noun(word: str) -> bool:
    return word in _judgments(NOUN_JUDGMENTS_TSV)[1]


def is_dictionary_predicate(stem: str) -> bool:
    """Whether stem+다 is a 표준국어대사전 predicate (둘러보 -> 둘러보다)."""
    return stem + "다" in _judgments(PREDICATE_JUDGMENTS_TSV)[1]


def class_of(lexeme: str) -> str | None:
    """Realization class of a lexeme id (걷다02 -> digeut_irregular)."""
    for entries in ambiguity_inventory().values():
        for e in entries:
            if e["lexeme"] == lexeme:
                return e["realization_class"]
    return None


def continuation_class(stem: str, v2: str) -> Tuple[str, str] | None:
    """(realization class, source) a following predicate stem points to.

    A 표준국어대사전 headword spelling the pair decides first (걷+어+차 ->
    걷어차다, regular); otherwise the judged sense of the predicate does
    (가다 -> 걷다02). None when neither names a class.
    """
    cls = compound_continuations().get((stem, v2))
    if cls:
        return cls, "headword"
    cls = class_of(judged_lexeme("predicate", stem, v2 + "다") or "")
    return (cls, "judged") if cls else None


@lru_cache(maxsize=1)
def bonmal_junmal() -> Dict[str, str]:
    """본말 -> 준말 for predicates, from 표준국어대사전.

    Which 어-linked compounds the dictionary registers is lexical, not
    phonological: 내어놓다 and 내어보내다 are headwords ('내놓다의 본말') while
    내어주다, 내어세우다 and 건네어주다 are not. Anything deriving the pair from
    the shape of the stem alone over-generates.
    """
    out: Dict[str, str] = {}
    with BONMAL_JUNMAL_TSV.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            out[row["bonmal"]] = row["junmal"]
    return out


@lru_cache(maxsize=1)
def compound_predicates() -> Dict[Tuple[str, str, str], Tuple[Tuple[str, str], ...]]:
    """(어간, 아/어, 다음 어간) -> registered spellings of the boundary.

    Un-spelled from 표준국어대사전 headwords at extraction time, so a run like
    자+아+내 looks up to its registered spelling(s): 자아 (preserve, 자아내다),
    깨/깨어 (contract/preserve doublet, 깨나다~깨어나다), 드러 (respell,
    드러나다). Runs with no row (가+아+보, 나+아+오) take the default deletion.
    """
    out: Dict[Tuple[str, str, str], Tuple[Tuple[str, str], ...]] = defaultdict(tuple)
    with COMPOUND_PREDICATES_TSV.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            key = (row["stem"], row["link"], row["next"])
            out[key] = out[key] + ((row["spelling"], row["kind"]),)
    return dict(out)


@lru_cache(maxsize=1)
def lexical_contractions() -> Dict[str, str]:
    """Full form -> contracted form, from 표준국어대사전 glosses.

    Covers contractions no productive rule derives: 어찌하여서 -> 어째서,
    그리하여도 -> 그래도.
    """
    out: Dict[str, str] = {}
    with CONTRACTIONS_TSV.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            out[row["full"]] = row["short"]
    return out


@lru_cache(maxsize=1)
def stem_doublets() -> Dict[str, str]:
    """복수 표준어 predicate pairs (여쭙다~여쭈다), both directions, stems only."""
    out: Dict[str, str] = {}
    with STEM_DOUBLETS_TSV.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            a, b = row["a"], row["b"]
            if len(a) > 1 and len(b) > 1:
                out.setdefault(a[:-1], b[:-1])
                out.setdefault(b[:-1], a[:-1])
    return out


@lru_cache(maxsize=1)
def junmal_stem_swaps() -> Dict[str, str]:
    """Predicate stem pairs the writer may pick freely, as stem->stem swaps.

    본말/준말 pairs (재미있 <-> 재밌) and 복수 표준어 doublets (여쭙 <-> 여쭈).
    Drops the 다 so the swap applies to the inflected stem, and includes both
    directions since either may be annotated.
    """
    table = bonmal_junmal()
    swaps: Dict[str, str] = {}
    for full, short in table.items():
        if len(full) > 1 and len(short) > 1:
            swaps.setdefault(full[:-1], short[:-1])
            swaps.setdefault(short[:-1], full[:-1])
    for src, dst in stem_doublets().items():
        swaps.setdefault(src, dst)
    return swaps


@lru_cache(maxsize=1)
def sait_siot() -> Dict[str, str]:
    """Plain compound spelling -> its 사이시옷 form, from 표준국어대사전.

    담배+불 is written 담뱃불, 장마+비 장맛비. Whether a compound takes 사이시옷 is
    not derivable from the morphemes (담뱃불 [담배뿔] but 머리말 [머리말]), so the
    generator can only offer the 사이시옷 form when the dictionary registers it.
    """
    out: Dict[str, str] = {}
    with SAIT_SIOT_TSV.open(encoding="utf-8", newline="") as f:
        rows = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            out[row["base"]] = row["sait"]
    return out
