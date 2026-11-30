"""Audit gold-input realization without changing corpora or accepting the input spelling.

Detailed corpus examples stay in the ignored output directory. Ordinary spelling
alternatives and competing lexical readings are counted separately.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

import ksurf
from ksurf.context import Context, _arguments
from ksurf.types import Morpheme
from k_nlp.morph.corpus import read_jsonl
from k_nlp.morph.schemes import rule_analysis, realization_pairs
from k_nlp.morph.evaluate import realization_results


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stripped(text):
    return "".join(c for c in text if unicodedata.category(c)[0] not in {"P", "S"})


def audit(scheme, args):
    source = args.data / scheme / (args.split + ".jsonl.gz")
    counts = Counter()
    missing = Counter()
    alternatives = Counter()
    examples = {}
    args.output.mkdir(parents=True, exist_ok=True)
    detail = args.output / (scheme + "-" + args.split + "-failures.jsonl")
    with detail.open("w", encoding="utf-8") as stream:
        for sentence_index, record in enumerate(read_jsonl(source), 1):
            rows = record["tokens"]
            parsed = tuple(tuple(Morpheme(form, tag) for form, tag in realization_pairs(
                scheme, rule_analysis(scheme, tuple(map(tuple, row["analysis"]))))
            ) for row in rows)
            surfaces = tuple(ksurf.engine.realize(row) if row else "" for row in parsed)
            results=realization_results(scheme,[tuple(map(tuple,r["analysis"])) for r in rows],
                                        context_policy=args.context_policy,models=args.models)
            for index, (row, morphs, result) in enumerate(zip(rows, parsed, results)):
                target = row["surface"]
                ordinary = {s for s in (result.surface, *result.alternatives) if s}
                readings = {r.surface for r in result.readings if r.surface}
                accepted = ordinary | readings
                counts["eojeols"] += 1
                counts["preferred_exact"] += result.surface == target
                counts["returned_set_covered"] += target in accepted
                if result.surface == target:
                    continue
                annotation = " + ".join(f + "/" + t for f, t in row["analysis"])
                key = (target, annotation, result.surface)
                if target in result.alternatives:
                    category = "spelling_alternative"
                    alternatives[key] += 1
                elif target in readings:
                    category = "lexical_reading"
                    alternatives[key] += 1
                else:
                    category = "uncovered"
                    missing[key] += 1
                counts[category] += 1
                counts["unresolved_preferred"] += result.surface is None
                literal = "".join(f for f, _ in row["analysis"])
                punctuation_only = any(stripped(s) == stripped(target) for s in accepted)
                if category == "uncovered":
                    counts["uncovered_literal_matches"] += literal == target
                    counts["uncovered_punctuation_only"] += punctuation_only
                item = {"category": category, "document": record.get("document", ""),
                        "sentence_id": record.get("id", ""), "index": index,
                        "surface": target, "analysis": row["analysis"],
                        "realization_input": [(m.form, m.pos) for m in morphs],
                        "preferred": result.surface, "alternatives": list(result.alternatives),
                        "readings": [r.surface for r in result.readings], "status": result.status,
                        "explanation": result.explanation, "literal_matches": literal == target,
                        "punctuation_only": punctuation_only,
                        "sentence": [r["surface"] for r in rows]}
                examples.setdefault(key, item)
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            if sentence_index % 10000 == 0:
                print(scheme, sentence_index, "sentences", counts["eojeols"], "eojeols", flush=True)
    def top(counter):
        return [{"count": n, **examples[key]} for key, n in counter.most_common(30)]
    report = {"scheme": scheme, "split": args.split, "input": "gold morphemes and native POS",
              "context_policy": args.context_policy,
              "reference_boundaries": True, "source_sha256": sha256(source),
              "source_code_sha256": args.code_hashes, "counts": dict(counts),
              "preferred_accuracy": counts["preferred_exact"] / counts["eojeols"],
              "returned_set_coverage": counts["returned_set_covered"] / counts["eojeols"],
              "variant_tolerant_accuracy": (counts["preferred_exact"] + counts["spelling_alternative"]) / counts["eojeols"],
              "frequent_uncovered": top(missing), "frequent_nonpreferred": top(alternatives)}
    model_path=args.models/"realization"/(scheme+"-arguments.json.gz")
    if args.context_policy=="arguments" and model_path.exists():
        report["lexical_model_sha256"]=sha256(model_path)
    path = args.output / (scheme + "-" + args.split + "-summary.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(scheme, json.dumps(report["counts"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schemes", nargs="+", choices=("sejong", "kaist", "penn"),
                        default=["sejong", "kaist", "penn"])
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--context-policy", choices=("legacy", "arguments"), default="arguments")
    parser.add_argument("--output", type=Path, default=Path("output/realization-audit"))
    args = parser.parse_args()
    args.code_hashes = {str(p): sha256(p) for p in sorted(Path("src").rglob("*.py"))}
    for scheme in args.schemes:
        audit(scheme, args)


if __name__ == "__main__":
    main()
