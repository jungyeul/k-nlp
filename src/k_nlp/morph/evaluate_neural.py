"""Score first-best neural analyses on the same declared native-corpus splits."""

import argparse
from collections import Counter
from itertools import islice, zip_longest
import json
from pathlib import Path

from .corpus import read_prepared, read_jsonl, write_jsonl, digest
from .model import TokenAnalysis
from .train import accumulate
from .evaluate import restoration
from .kanana import choose_candidate


def summarize(counts):
    n = counts["tokens"]
    return {"segmentation_f1": 2 * counts["matched_morphemes"] / max(1, counts["gold_morphemes"] + counts["predicted_morphemes"]),
            "exact_full_analysis": counts["joint_exact"] / n,
            "restoration_exact": counts["predicted_restoration_exact"] / n,
            "restoration_coverage": counts["predicted_restoration_coverage"] / n,
            "gold_restoration_exact": counts["gold_restoration_exact"] / n,
            "gold_restoration_coverage": counts["gold_restoration_coverage"] / n}


def hybrid_predictions(source, weights, references):
    def words():
        for record in read_jsonl(source):
            for surface, options, scores in zip(record["words"], record["options"], record["scores"]):
                options = [(tuple(map(tuple, a)), score) for a, score in options]
                yield TokenAnalysis(surface, choose_candidate(options, scores, weights),
                                    candidates=tuple(a for a, _ in options))
    predictions = iter(words())
    for rows in references:
        current = tuple(islice(predictions, len(rows)))
        if len(current) != len(rows):
            raise ValueError("incomplete Kanana predictions")
        yield current
    if next(predictions, None) is not None:
        raise ValueError("extra Kanana predictions")


def predict_stanza(args, split):
    from .stanza_backend import StanzaModel
    model = StanzaModel(args.scheme, args.models / "stanza" / args.scheme, args.device)
    source = iter(read_prepared(args.prepared / args.scheme / f"{split}.jsonl.gz"))
    def predictions():
        count = 0
        while batch := list(islice(source, 16)):
            values = model.analyze_many([[r.surface for r in rows] for rows in batch])
            for rows in values:
                count += len(rows)
                yield [{"surface": r.surface, "analysis": r.morphemes} for r in rows]
            if count // 10000 != (count - sum(len(r) for r in values)) // 10000:
                print(args.scheme, "Stanza", split, count, "eojeols decoded", flush=True)
    write_jsonl(args.data / args.scheme / f"{split}.stanza.jsonl.gz", predictions())


def score(args, split):
    prepared = args.prepared / args.scheme / f"{split}.jsonl.gz"
    references = read_prepared(prepared)
    if args.backend == "kanana":
        weights = json.loads((args.models / "kanana" / args.scheme / "calibration.json").read_text())["weights"]
        epoch = json.loads((args.models / "kanana" / args.scheme / "calibration.json").read_text())["epoch"]
        scored = args.data / args.scheme / ("test.kanana.jsonl.gz" if split == "test" else f"dev.kanana-epoch-{epoch}.jsonl.gz")
        predictions = hybrid_predictions(scored, weights, read_prepared(prepared))
    else:
        path = args.data / args.scheme / f"{split}.stanza.jsonl.gz"
        predictions = (tuple(TokenAnalysis(r["surface"], tuple(map(tuple, r["analysis"]))) for r in rows)
                       for rows in read_jsonl(path))
    counts = Counter()
    for rows, result in zip_longest(references, predictions):
        if rows is None or result is None or len(rows) != len(result):
            raise ValueError("every declared eojeol must receive exactly one prediction")
        for row, pred in zip(rows, result):
            if row.surface != pred.surface:
                raise ValueError("fixed-boundary predictions must retain the source spelling")
            accumulate(counts, pred.morphemes, row.analysis)
            counts["empty_predictions"] += not bool(pred.morphemes)
            if args.backend == "kanana":
                counts["gold_in_shortlist"] += row.analysis in pred.candidates
        for label, analyses in (("predicted", [r.morphemes for r in result]), ("gold", [r.analysis for r in rows])):
            for row, (preferred, accepted) in zip(rows, restoration(args.scheme, analyses, models=args.models)):
                counts[label + "_restoration_exact"] += preferred == row.surface
                counts[label + "_restoration_coverage"] += row.surface in accepted
    manifest = json.loads((args.prepared / "manifest.json").read_text())[args.scheme][split]
    if counts["tokens"] != manifest["counts"]["tokens"]:
        raise ValueError("the complete split must be evaluated")
    directory = args.models / args.backend / args.scheme
    config = json.loads((directory / "config.json").read_text())
    report = {"scheme": args.scheme, "backend": args.backend, "split": split, "boundary_condition": "reference sentences and eojeols",
              "reference": manifest, "configuration": config, "counts": dict(counts), "metrics": summarize(counts),
              "model_sha256": {name: digest(directory / name) for name in (
                  ("adapter.pt",) if args.backend == "kanana" else
                  ("pos.pt", "lemma.pt", "tokenize.pt", "forward_charlm.pt", "backward_charlm.pt", "morphemes.json.gz"))}}
    if args.backend == "kanana":
        report["calibration"] = json.loads((directory / "calibration.json").read_text())
        report["metrics"]["candidate_coverage"] = counts["gold_in_shortlist"] / counts["tokens"]
        export = args.data / args.scheme / f"{split}.symbolic.json"
        report["symbolic_model_sha256"] = json.loads(export.read_text())["model_sha256"]
        report["candidate_export_sha256"] = digest(args.data / args.scheme / f"{split}.candidates.jsonl.gz")
    if args.backend == "stanza":
        report["pretrain_sha256"] = digest((directory / config["pretrain"]).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.scheme}-{args.backend}-{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.scheme, args.backend, split, report["metrics"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--scheme", choices=("sejong", "kaist", "penn"), required=True)
    parser.add_argument("--backend", choices=("stanza", "kanana"), required=True)
    parser.add_argument("--split", choices=("dev", "test", "both"), default="both")
    parser.add_argument("--data", type=Path, default=Path(".data/neural"))
    parser.add_argument("--prepared", type=Path, default=Path(".data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    for split in (("dev", "test") if args.split == "both" else (args.split,)):
        if args.action == "predict":
            if args.backend != "stanza":
                raise ValueError("Kanana predictions are scored during adapter calibration")
            predict_stanza(args, split)
        else:
            score(args, split)


if __name__ == "__main__":
    main()
