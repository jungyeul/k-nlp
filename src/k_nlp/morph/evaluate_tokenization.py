"""Measure raw-text boundaries and complete analyses without boundary hints."""

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

from .corpus import read_jsonl, Token
from .train import accumulate
from .stanza_backend import StanzaModel, tagged_morphemes


def paragraph(rows):
    parts, gold, sentences = [], {}, set()
    offset = 0
    for sentence in rows:
        for word in sentence:
            if parts:
                parts.append(" ")
                offset += 1
            start = offset
            parts.append(word.surface)
            offset += len(word.surface)
            gold[start, offset] = word.analysis
        sentences.add(offset)
    return "".join(parts), gold, sentences


def evaluate(args):
    source = read_jsonl(args.prepared / args.scheme / "test.jsonl.gz")
    model = StanzaModel(args.scheme, args.models / "stanza" / args.scheme, args.device)
    counts = Counter()
    for document, records in groupby(source, key=lambda record: record["document"]):
        batch = [tuple(Token(r["surface"], tuple(map(tuple, r["analysis"]))) for r in record["tokens"]) for record in records]
        text, gold, sentence_ends = paragraph(batch)
        doc = model.pipeline(text)
        model._decode(doc)
        predicted, ends = {}, set()
        for sentence in doc.sentences:
            for token in sentence.tokens:
                span = token.start_char, token.end_char
                if len(token.words) != 1:
                    raise ValueError("native eojeol tokenization does not use MWT expansion")
                word = token.words[0]
                analysis = tagged_morphemes(word.lemma, word.xpos)
                predicted[span] = analysis if all(t in model.allowed_tags for _, t in analysis) else ()
            if sentence.tokens:
                ends.add(sentence.tokens[-1].end_char)
        counts["gold_tokens"] += len(gold)
        counts["predicted_tokens"] += len(predicted)
        counts["matched_tokens"] += len(gold.keys() & predicted.keys())
        counts["gold_sentences"] += len(sentence_ends)
        counts["predicted_sentences"] += len(ends)
        counts["matched_sentence_ends"] += len(ends & sentence_ends)
        for span, analysis in gold.items():
            accumulate(counts, predicted.get(span, ()), analysis)
        for span, analysis in predicted.items():
            if span not in gold:
                counts["predicted_morphemes"] += len(analysis)
    metrics = {"tokenization_f1": 2 * counts["matched_tokens"] / (counts["gold_tokens"] + counts["predicted_tokens"]),
               "sentence_boundary_f1": 2 * counts["matched_sentence_ends"] / (counts["gold_sentences"] + counts["predicted_sentences"]),
               "exact_full_analysis": counts["joint_exact"] / counts["gold_tokens"],
               "segmentation_f1": 2 * counts["matched_morphemes"] / (counts["gold_morphemes"] + counts["predicted_morphemes"])}
    manifest = json.loads((args.prepared / "manifest.json").read_text())[args.scheme]["test"]
    if counts["gold_tokens"] != manifest["counts"]["tokens"]:
        raise ValueError("raw-text scoring must retain all test eojeols")
    report = {"scheme": args.scheme, "backend": "stanza", "boundary_condition": "raw text",
              "documents": "original source-file groups; sentences joined by spaces without boundary hints",
              "reference": manifest, "counts": dict(counts), "metrics": metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.scheme, "raw-text", metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=("sejong", "penn", "kaist"), required=True)
    parser.add_argument("--prepared", type=Path, default=Path(".data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())
