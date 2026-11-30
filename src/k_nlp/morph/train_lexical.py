"""Learn realization-class preferences from training analyses and argument frames."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import ksurf
from ksurf.context import realization_context
from ksurf.selection import LexicalEvidence, predicate_stem
from ksurf.types import Morpheme
from .corpus import read_jsonl, digest
from .schemes import rule_analysis, realization_pairs


def examples(path, scheme, counts):
    for record in read_jsonl(path):
        rows = record["tokens"]
        counts["eojeols"] += len(rows)
        candidates = []
        for i, row in enumerate(rows):
            analysis = tuple(map(tuple, row["analysis"]))
            internal = rule_analysis(scheme, analysis)
            morphs = tuple(Morpheme(f, t) for f, t in realization_pairs(scheme, internal))
            if ksurf.disambiguate.needs_context(morphs):
                candidates.append((i, morphs))
        if not candidates:
            continue
        parsed = tuple(tuple(Morpheme(f, t) for f, t in realization_pairs(
            scheme, rule_analysis(scheme, tuple(map(tuple, row["analysis"]))))) for row in rows)
        surfaces = tuple(ksurf.engine.realize(m) if m else "" for m in parsed)
        for i, morphs in candidates:
            counts["ambiguous_inventory_tokens"] += 1
            visible = list(morphs)
            prefix = ""
            while visible and visible[0].pos in {"SF", "SP", "SS", "SE", "SO", "SW"}:
                prefix += visible.pop(0).form
            classes = {e["realization_class"] for e in ksurf.lexicon.readings_for(visible[0].form, visible[0].pos)}
            matches = []
            for cls in sorted(classes):
                anchor = ksurf.engine.realize_as(visible, cls)
                forms = {anchor}
                if prefix + anchor != rows[i]["surface"]:
                    forms |= ksurf.accepted.forms_for(visible, anchor)
                if rows[i]["surface"] in {prefix + f for f in forms}:
                    matches.append(cls)
            if len(matches) != 1:
                counts["neutral_or_unmatched"] += 1
                continue
            context = realization_context(parsed, i, surfaces)
            counts["uniquely_labeled"] += 1
            yield predicate_stem(morphs), matches[0], context


def train(args, scheme):
    model = LexicalEvidence()
    training = Counter()
    train_path = args.data / scheme / "train.jsonl.gz"
    dev_path = args.data / scheme / "dev.jsonl.gz"
    for stem, cls, context in examples(train_path, scheme, training):
        model.update(stem, cls, context.arguments, context)
    print(scheme, "training", dict(training), flush=True)
    development = Counter()
    scores = [(cls, model.components(stem, context.arguments, context))
              for stem, cls, context in examples(dev_path, scheme, development)]
    best = None
    for weights in itertools.product((0, 0.5, 1, 2), repeat=3):
        if weights == (0, 0, 0):
            continue
        for prior in (0.5, 1):
            current = (*weights, prior)
            correct = sum(bool(values) and max(values, key=lambda key: sum(
                w*x for w, x in zip(current, values[key]))) == cls for cls, values in scores)
            key = (correct, -sum(weights), -weights[2], prior)
            if best is None or key > best[0]:
                best = (key, current)
    model.weights = best[1] if best else (1, 1, 0.5, 1)
    model.state["training"] = {"scheme": scheme, "source_sha256": digest(train_path),
                               "counts": dict(training), "labels": "unique class-compatible training surface"}
    model.state["development"] = {"source_sha256": digest(dev_path), "counts": dict(development),
                                  "correct": best[0][0] if best else 0,
                                  "objective": "realization class on uniquely identifiable development forms"}
    destination = args.models / "realization" / (scheme + "-arguments.json.gz")
    model.save(destination)
    print(scheme, "weights", model.weights, "development", model.state["development"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schemes", nargs="+", choices=("sejong", "kaist", "penn"), default=["sejong", "kaist", "penn"])
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    for scheme in args.schemes:
        train(args, scheme)


if __name__ == "__main__":
    main()
