"""Sentence-level results used by the public K-NLP modules."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .morph.model import Generation, TokenAnalysis


@dataclass(frozen=True)
class SentenceAnalysis(Sequence):
    """Iterable eojeol analyses, retaining the selected POS scheme and model root.

    Indexing returns a TokenAnalysis. Slicing retains the sentence metadata.
    The model root is used only to reuse lexical evidence during generation.
    """

    words: tuple[TokenAnalysis, ...]
    pos: str = "sejong"
    backend: str = "rules"
    models: Path | None = field(default=None, repr=False, compare=False)

    def __len__(self):
        return len(self.words)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return SentenceAnalysis(self.words[index], self.pos, self.backend, self.models)
        return self.words[index]

    def as_dict(self):
        return {"pos": self.pos, "backend": self.backend,
                "words": [asdict(word) for word in self.words]}


@dataclass(frozen=True)
class SentenceGeneration(Sequence):
    """Generated sentence and per-eojeol decisions.

    surface is None if any eojeol has no preferred spelling. Its alternative
    lexical readings remain available in eojeols; they are never inserted as
    if a lexical decision had been made. Empty input yields an empty string.
    """

    surface: str | None
    eojeols: tuple[Generation, ...]
    pos: str = "sejong"
    inferred_tags: bool = False

    def __len__(self):
        return len(self.eojeols)

    def __getitem__(self, index):
        return self.eojeols[index]

    @property
    def unresolved(self):
        """Zero-based eojeol indices without a preferred spelling."""
        return tuple(i for i, word in enumerate(self.eojeols) if word.surface is None)

    def as_dict(self):
        return asdict(self)
