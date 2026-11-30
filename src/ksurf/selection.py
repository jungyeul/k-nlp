"""Small corpus-trained lexical selection for ambiguous realization classes.

The model sees canonical analyses, argument heads/cases and nearby analyses.
It never receives the observed spelling of the target at inference.
"""

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

from . import lexicon

PUNCT = {"SF", "SP", "SS", "SE", "SO", "SW"}
CONTENT = {"NNG", "NNP", "NP", "VV", "VA", "VX", "VCP", "VCN", "XSV", "XSA"}


def predicate_stem(morphemes):
    return next((m.form for m in morphemes if m.pos not in PUNCT), "")


def features(stem, arguments, context):
    result = {"argument": set(), "semantic": set(), "context": set()}
    cases = set()
    for arg in arguments:
        if arg.case in {"V2", "QUOT", "ABOUT"}:
            continue
        result["argument"].add(arg.case + "|" + arg.head)
        result["argument"].add("*|" + arg.head)
        cases.add(arg.case)
        sense = lexicon.judged_lexeme("noun", stem, arg.head)
        cls = lexicon.class_of(sense) if sense else None
        if cls:
            result["semantic"].add(arg.case + "|" + cls)
    result["semantic"].add("cases|" + ",".join(sorted(cases)))
    if context is not None:
        for offset in (-2, -1, 1, 2):
            i = context.index + offset
            if not 0 <= i < len(context.eojeols):
                continue
            for morph in context.eojeols[i]:
                if morph.pos in CONTENT:
                    result["context"].add(str(offset) + "|" + morph.pos + "|" + morph.form)
    return result


class LexicalEvidence:
    def __init__(self, state=None):
        self.state = state or {"version": 1, "priors": {}, "features": {}, "weights": [1, 1, 0.5, 1]}
        self.priors = {s: Counter(v) for s, v in self.state["priors"].items()}
        self.tables = self.state["features"]
        self.weights = tuple(self.state["weights"])

    def update(self, stem, cls, arguments, context):
        self.priors.setdefault(stem, Counter())[cls] += 1
        for kind, keys in features(stem, arguments, context).items():
            table = self.tables.setdefault(stem, {}).setdefault(kind, {})
            for key in keys:
                row = table.setdefault(key, {})
                row[cls] = row.get(cls, 0) + 1

    def has_argument_evidence(self, stem, arguments):
        table = self.tables.get(stem, {}).get("argument", {})
        return any(sum(table.get("*|" + arg.head, {}).values()) >= 2
                   for arg in arguments if arg.case not in {"V2", "QUOT", "SRC", "ABOUT"})

    def argument_choice(self, stem, arguments):
        table = self.tables.get(stem, {}).get("argument", {})
        for arg in reversed(arguments):
            if arg.case in {"V2", "QUOT", "SRC", "ABOUT"}:
                continue
            for key in (arg.case + "|" + arg.head, "*|" + arg.head):
                values = sorted(table.get(key, {}).items(), key=lambda p: (-p[1], p[0]))
                if not values or values[0][1] < 2:
                    continue
                other = values[1][1] if len(values) > 1 else 0
                if values[0][1] >= 3 * max(1, other):
                    return values[0][0]
        return None

    def components(self, stem, arguments, context):
        counts = self.priors.get(stem)
        if not counts:
            return {}
        classes = sorted({e["realization_class"] for e in lexicon.readings_for(stem, context.target[0].pos)
                          } if context is not None and context.target else counts)
        # A leading quotation mark does not change the possible predicate classes.
        if context is not None:
            head = next((m for m in context.target if m.pos not in PUNCT), None)
            if head:
                classes = sorted({e["realization_class"] for e in lexicon.readings_for(stem, head.pos)})
        if not classes:
            classes = sorted(counts)
        total = sum(counts.values()) + 0.5 * len(classes)
        prior = {cls: (counts[cls] + 0.5) / total for cls in classes}
        out = {cls: [0.0, 0.0, 0.0, math.log(prior[cls])] for cls in classes}
        for index, (kind, keys) in enumerate(features(stem, arguments, context).items()):
            table = self.tables.get(stem, {}).get(kind, {})
            rows = [table[key] for key in keys if key in table]
            if not rows:
                continue
            for cls in classes:
                out[cls][index] = sum(math.log((row.get(cls, 0) + prior[cls]) /
                                               (sum(row.values()) + 1)) - math.log(prior[cls])
                                      for row in rows) / len(rows)
        return out

    def choose(self, stem, arguments, context):
        values = self.components(stem, arguments, context)
        return max(values, key=lambda cls: sum(w*x for w, x in zip(self.weights, values[cls]))) if values else None

    def save(self, path):
        self.state.update(priors={s: dict(v) for s, v in self.priors.items()},
                          features=self.tables, weights=list(self.weights))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            json.dump(self.state, stream, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return cls(json.load(stream))
