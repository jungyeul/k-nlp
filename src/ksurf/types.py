"""Public data types for K-SURF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Sequence, Tuple

# Provenance of a lexical/argument entry, following the paper's taxonomy.
# dictionary-supported: 표준국어대사전 (inventory, frames, headword continuations).
# AI-proposed: Gemma 4 (noun and predicate judgments).
# human-validated: hand-set rules (time/place cues).
# corpus-attested: KLUE/NIKL, only when mined for deployment (--ca-mode memorize).
CORPUS_ATTESTED = "corpus-attested"
DICTIONARY_SUPPORTED = "dictionary-supported"
AI_PROPOSED = "AI-proposed"
HUMAN_VALIDATED = "human-validated"

# restore() outcomes.
RESOLVED = "resolved"
AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class Morpheme:
    """One canonical morpheme and its part-of-speech label."""

    form: str
    pos: str

    @staticmethod
    def parse(mor: str, pos: str) -> Tuple["Morpheme", ...]:
        """Build a morpheme sequence from `+`-joined CMOR/CPOS strings."""
        forms = [f for f in mor.split("+") if f]
        tags = [t for t in pos.split("+") if t]
        if len(forms) != len(tags):
            raise ValueError(f"morpheme/POS length mismatch: {mor!r} vs {pos!r}")
        return tuple(Morpheme(f, t) for f, t in zip(forms, tags))


@dataclass(frozen=True)
class Argument:
    """A predicate argument used for lexical disambiguation.

    `head` is the noun (길); `case` an optional grammatical case label (NOM,
    ACC, DAT, LOC, INS, ...), which the frame-signal layer reads.
    """

    head: str
    case: str = ""


@dataclass(frozen=True)
class Reading:
    """One lexical reading of an ambiguous stem, with the surface it yields."""

    lexeme: str
    realization_class: str
    surface: str
    provenance: str = ""


@dataclass(frozen=True)
class RestoreResult:
    """What `restore()` returns.

    `surface` is None when the input stays ambiguous — the system does not
    pick a reading the evidence does not support.
    """

    surface: str | None
    alternatives: Tuple[str, ...] = ()
    status: str = RESOLVED
    lexeme: str = ""
    realization_class: str = ""
    explanation: str = ""
    readings: Tuple[Reading, ...] = ()
    provenance: str = ""

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "surface": self.surface,
            "alternatives": list(self.alternatives),
            "status": self.status,
        }
        if self.lexeme:
            out["lexeme"] = self.lexeme
        if self.realization_class:
            out["realization_class"] = self.realization_class
        if self.explanation:
            out["explanation"] = self.explanation
        if self.provenance:
            out["provenance"] = self.provenance
        if self.readings:
            out["readings"] = [
                {
                    "lexeme": r.lexeme,
                    "realization_class": r.realization_class,
                    "surface": r.surface,
                    "provenance": r.provenance,
                }
                for r in self.readings
            ]
        return out
