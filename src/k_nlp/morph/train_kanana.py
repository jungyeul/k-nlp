"""Train native-tag Kanana adapters and calibrate symbolic candidate reranking."""

import argparse
from collections import Counter
from itertools import islice
import json
import math
from pathlib import Path
import random
import shutil

from .corpus import read_jsonl, write_jsonl, read_prepared, digest
from .neural_data import MAX_SLOTS, chunk_ranges
from .kanana import MODEL, REVISION, symbolic_options, choose_candidate
from .model import MorphModel
from .train import accumulate, measures


def atomic_save(path, value):
    import torch
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def export_candidates(data, models, scheme, destination):
    model = MorphModel(models / scheme)
    source = data / scheme
    target = destination / scheme
    target.mkdir(parents=True,exist_ok=True)
    for split in ("dev", "test"):
        count = Counter()
        def rows():
            for reference in read_prepared(source / f"{split}.jsonl.gz"):
                words, options = symbolic_options(model, [row.surface for row in reference])
                for row, group in zip(reference, options):
                    accumulate(count, group[0][0] if group else (), row.analysis)
                    count["gold_in_shortlist"] += row.analysis in {a for a, _ in group}
                for start, end in chunk_ranges(words):
                    yield {"words": words[start:end], "options": options[start:end],
                           "gold": [row.analysis for row in reference[start:end]]}
        output = target / f"{split}.candidates.jsonl.gz"
        write_jsonl(output, rows())
        report = {"counts": dict(count), "metrics": measures(count),
                  "model_sha256": {p.name: digest(p) for p in (models / scheme).glob("*.gz")}}
        (target / f"{split}.symbolic.json").write_text(json.dumps(report, indent=2) + "\n")
        print(scheme, split, "candidate export", report["metrics"], flush=True)


def buckets(records, size, seed):
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    groups = []
    for start in range(0, len(indices), size * 24):
        current = sorted(indices[start:start + size * 24], key=lambda i: len(records[i][1]))
        groups.extend(current[i:i + size] for i in range(0, len(current), size))
    rng.shuffle(groups)
    return [[records[i] for i in group] for group in groups]


def score_candidates(scorer, source, output, batch_size):
    records = iter(read_jsonl(source))
    def predictions():
        while batch := list(islice(records, batch_size)):
            scores = scorer.score_many([(r["words"], r["options"]) for r in batch])
            for record, values in zip(batch, scores):
                yield {**record, "scores": values}
    write_jsonl(output, predictions())


def calibrate(path):
    grid = [(s, e, t) for s in (1.0, 0.5, 0.0) for e in (0.0, 0.25, 0.5, 1.0, 2.0)
            for t in (0.0, 0.25, 0.5, 1.0, 2.0) if s + e + t > 0]
    counts = {weights: Counter() for weights in grid}
    for record in read_jsonl(path):
        for gold, options, scores in zip(record["gold"], record["options"], record["scores"]):
            gold = tuple(map(tuple, gold))
            options = [(tuple(map(tuple, a)), score) for a, score in options]
            for weights, local in counts.items():
                prediction = choose_candidate(options, scores, weights)
                accumulate(local, prediction, gold)
    best = max(grid, key=lambda w: (counts[w]["joint_exact"], measures(counts[w])["segmentation_f1"]))
    return {"weights": best, "objective": "exact full analysis, segmentation F1 breaks ties",
            "metrics": measures(counts[best]), "counts": dict(counts[best]),
            "grid": [{"weights": w, "metrics": measures(c)} for w, c in counts.items()]}


def train(args):
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from .kanana_network import NeuralAnalyzer, compile_records, make_batch, loss_denominators
    from .kanana import KananaScorer
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    root = args.models / "kanana" / args.scheme
    root.mkdir(parents=True, exist_ok=True)
    source = args.data / args.scheme
    manifest = json.loads((source / "manifest.json").read_text())
    edits, tags = json.loads((source / "vocab.json").read_text())
    folder = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)
    records = compile_records(read_jsonl(source / "train.targets.jsonl.gz"), tokenizer,
                              {a: i for i, a in enumerate(edits)}, {t: i for i, t in enumerate(tags)}, training=True)
    assert len(records) == manifest["counts"]["train"]["chunks"]
    config = {"scheme": args.scheme, "model": MODEL, "revision": REVISION, "epochs": args.epochs,
              "seed": args.seed, "batch_size": args.batch_size, "micro_batch_size": args.micro_batch,
              "learning_rate": args.learning_rate, "max_slots": MAX_SLOTS,
              "training_source": manifest["source"]["train"], "linguistic_rules_in_neural_training": False}
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    model = NeuralAnalyzer(folder, len(edits), len(tags)).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    total_steps = args.epochs * math.ceil(len(records) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
        min(1.0, (step + 1) / max(1, total_steps // 10)) * max(0.12, 1 - step / total_steps))
    edit_weights = torch.full((len(edits),), 1.5, device=device)
    edit_weights[0] = 1
    tag_weights = torch.ones(len(tags), device=device)
    tag_weights[0] = 0.75
    start, step, seen = 0, 0, 0
    resume = root / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("resume configuration differs")
        model.load_state_dict(state["trainable"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, step, seen = state["epoch"], state["steps"], state["seen_chunks"]
        del state
    def adapter():
        return {"trainable": {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
                "edits": edits, "tags": tags}
    for epoch in range(start, args.epochs):
        torch.manual_seed(args.seed + epoch)
        model.train()
        local_seen = 0
        for batch in buckets(records, args.batch_size, args.seed + epoch):
            denominators = torch.tensor(loss_denominators(batch), device=device).clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0
            for offset in range(0, len(batch), args.micro_batch):
                small = batch[offset:offset + args.micro_batch]
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    inputs, actions, labels = make_batch(small, device, tokenizer.pad_token_id or 0, True)
                    features = model.encode_features(*inputs)
                    active = actions != -100
                    eloss = F.cross_entropy(model.edits(features[active]), actions[active], weight=edit_weights, reduction="sum")
                    active = (labels != -100).any(-1)
                    tloss = F.cross_entropy(model.tags(features[active]).reshape(-1, len(tags)),
                                           labels[active].reshape(-1), weight=tag_weights, reduction="sum")
                    loss = eloss / denominators[0] + tloss / denominators[1]
                loss.backward()
                loss_value += loss.detach().item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("non-finite Kanana training loss")
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            seen += len(batch)
            local_seen += len(batch)
            if step == 1 or step % 50 == 0:
                print(args.scheme, "epoch", epoch + 1, "step", step, "/", total_steps, "loss", round(loss_value, 4), flush=True)
            if args.smoke:
                return
        assert local_seen == len(records)
        current = adapter()
        atomic_save(root / f"epoch-{epoch + 1}.pt", current)
        atomic_save(resume, {**current, "config": config, "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "steps": step, "seen_chunks": seen})
        print(args.scheme, "completed epoch", epoch + 1, "chunks", local_seen, flush=True)
    assert seen == len(records) * args.epochs
    del model, optimizer, records, parameters
    torch.cuda.empty_cache()
    by_epoch = []
    for epoch in range(1, args.epochs + 1):
        shutil.copyfile(root / f"epoch-{epoch}.pt", root / "adapter.pt")
        scorer = KananaScorer(root, args.device)
        target = source / f"dev.kanana-epoch-{epoch}.jsonl.gz"
        score_candidates(scorer, source / "dev.candidates.jsonl.gz", target, args.predict_batch)
        calibration = calibrate(target)
        by_epoch.append({"epoch": epoch, **calibration})
        del scorer
        torch.cuda.empty_cache()
    best = max(by_epoch, key=lambda r: (r["metrics"]["eojeol_joint_accuracy"], r["metrics"]["segmentation_f1"]))
    shutil.copyfile(root / f"epoch-{best['epoch']}.pt", root / "adapter.pt")
    (root / "calibration.json").write_text(json.dumps(best, indent=2) + "\n")
    scorer = KananaScorer(root, args.device)
    score_candidates(scorer, source / "test.candidates.jsonl.gz", source / "test.kanana.jsonl.gz", args.predict_batch)
    print(args.scheme, "training and test scoring complete", best["epoch"], best["weights"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "train"))
    parser.add_argument("--scheme", choices=("kaist", "penn"), required=True)
    parser.add_argument("--data", type=Path, default=Path(".data/neural"))
    parser.add_argument("--prepared", type=Path, default=Path(".data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--predict-batch", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0004)
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "export":
        export_candidates(args.prepared, args.models, args.scheme, args.data)
    else:
        train(args)


if __name__ == "__main__":
    main()
