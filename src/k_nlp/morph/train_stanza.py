"""Train Stanza's tokenizer, character LMs, native tagger, and canonical decoder."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

from .corpus import digest

BERT = "klue/bert-base"
STANZA_VERSION = "1.11.1"


def invoke(module, flags):
    wrapper = ("import os,sys,runpy,torch; "
               "torch.cuda.set_per_process_memory_fraction(float(os.environ['K_NLP_CUDA_FRACTION']), "
               "torch.device(os.environ['K_NLP_TRAIN_DEVICE'])) if torch.cuda.is_available() else None; "
               "sys.argv=sys.argv[1:]; runpy.run_module(sys.argv[0],run_name='__main__')")
    subprocess.run([sys.executable, "-c", wrapper, module, *map(str, flags)], check=True)


def settings(args):
    source = args.data / args.scheme
    root = (args.models / "stanza" / args.scheme).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pretrain = args.models / "stanza" / "resources" / "ko" / "pretrain" / "conll17.pt"
    if not pretrain.exists():
        raise FileNotFoundError("download Stanza's Korean conll17 pretrain into models/stanza/resources first")
    meta = json.loads((source / "manifest.json").read_text())
    config = {"scheme": args.scheme, "stanza_version": STANZA_VERSION, "epochs": args.epochs,
              "seed": args.seed, "bert_model": args.bert_model, "bert_finetune": True,
              "embedding_channels": ["learned word", "static conll17 word vectors", "forward character LM",
                                     "backward character LM", "fine-tuned BERT"],
              "character_lm_hidden_dim": 512,
              "pos_max_sentences": args.batch_size, "pos_max_tokens": args.max_tokens,
              "pos_learning_rate": 0.003, "bert_learning_rate": 0.00002,
              "bert_hidden_layers": 12,
              "bert_attention_implementation": args.bert_attention,
              "ordinary_character_encoder": "replaced by pretrained character LMs in stock Stanza",
              "whole_eojeol_analysis_lookup": False, "lemma_conditioning": meta["lemma_conditioning"],
              "tokenizer": "tokenize.pt", "pos": "pos.pt", "lemma": "lemma.pt",
              "forward_charlm": "forward_charlm.pt", "backward_charlm": "backward_charlm.pt",
              "pretrain": "../resources/ko/pretrain/conll17.pt", "source": meta["source"]}
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(source / "morphemes.json.gz", root / "morphemes.json.gz")
    return source, root, pretrain, meta


def tokenizer(args, source, root):
    manifest = json.loads((source / "manifest.json").read_text())
    empty_mwt = root / "empty-mwt.json"
    empty_mwt.write_text("[]\n")
    # Stanza samples paragraph spans; explicitly use its epoch-derived step budget.
    with (source / "train.txt").open() as stream:
        paragraphs = sum(line == "\n" for line in stream)
    steps = max(1, math.ceil(manifest["counts"]["train"]["sentences"] / 32) * args.epochs)
    invoke("stanza.models.tokenizer", ["--txt_file", source / "train.txt", "--label_file", source / "train.labels",
        "--dev_txt_file", source / "dev.txt", "--dev_label_file", source / "dev.labels",
        "--dev_conll_gold", source / "dev.conllu", "--lang", "ko", "--shorthand", "ko_" + args.scheme,
        "--save_dir", root, "--save_name", str(root / "tokenize.pt"), "--epochs", args.epochs,
        "--mwt_json_file", empty_mwt,
        "--steps", steps, "--eval_steps", max(100, steps // args.epochs),
        "--max_steps_before_stop", steps + 1, "--no_use_mwt", "--seed", args.seed, "--device", args.device])
    (root / "tokenizer-training.json").write_text(json.dumps({"steps": steps, "paragraphs": paragraphs,
        "sampling": "Stanza sampled character spans; steps scaled from training sentences; not claimed as complete passes"}, indent=2) + "\n")


def charlm(args, source, root):
    for direction in ("forward", "backward"):
        destination = root / (direction + "_charlm.pt")
        if destination.exists() and (root / (direction + "-complete.json")).exists():
            continue
        invoke("stanza.models.charlm", ["--train_file", source / "train.txt", "--eval_file", source / "dev.txt",
            "--shorthand", "ko_" + args.scheme, "--direction", direction,
            "--epochs", args.epochs, "--char_hidden_dim", 512, "--batch_size", 32,
            "--bptt_size", 128, "--cutoff", 1, "--eval_steps", -1,
            "--save_dir", root, "--save_name", destination.name,
            "--vocab_save_name", direction + "-vocab.pt", "--seed", args.seed, "--device", args.device])
        (root / (direction + "-complete.json")).write_text(json.dumps({"epochs": args.epochs,
            "training_text_sha256": digest(source / "train.txt")}) + "\n")


def strip_lemma_dictionary(path):
    import torch
    from .train_kanana import atomic_save
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint.get("dicts"), tuple) or len(checkpoint["dicts"]) != 2:
        raise ValueError("unexpected Stanza lemma dictionary format")
    checkpoint["dicts"] = ({}, {})
    checkpoint["config"]["ensemble_dict"] = False
    atomic_save(path, checkpoint)


def lemma(args, source, root):
    maximum = json.loads((source / "manifest.json").read_text())["max_decode_characters"]
    invoke("stanza.models.lemmatizer", ["--train_file", source / "train.lemma.conllu",
        "--eval_file", source / "dev.lemma.conllu", "--shorthand", "ko_" + args.scheme,
        "--save_dir", root, "--save_name", "lemma.pt", "--num_epoch", args.epochs,
        "--no_dict", "--batch_size", 64, "--max_dec_len", maximum,
        "--seed", args.seed, "--device", args.device])
    strip_lemma_dictionary(root / "lemma.pt")


def sentence_batches(dataset, seed, max_sentences, max_tokens):
    order = list(range(len(dataset)))
    random.Random(seed).shuffle(order)
    result = []
    for start in range(0, len(order), max_sentences * 64):
        group = sorted(order[start:start + max_sentences * 64], key=lambda i: len(dataset.data[i].text))
        current, tokens = [], 0
        for i in group:
            length = len(dataset.data[i].text)
            if current and (len(current) == max_sentences or tokens + length > max_tokens):
                result.append(current)
                current, tokens = [], 0
            current.append(i)
            tokens += length
        if current:
            result.append(current)
    random.Random(seed).shuffle(result)
    return result


def pos(args, source, root, pretrain):
    import torch
    from stanza.models import tagger
    from stanza.models.common import utils
    from stanza.models.common.foundation_cache import FoundationCache
    from stanza.models.pos import data as pos_data
    from stanza.models.pos.vocab import XPOSVocab
    from stanza.models.pos.trainer import Trainer
    from stanza.utils.conll import CoNLL
    from .train_kanana import atomic_save
    utils.set_random_seed(args.seed)
    torch.set_num_threads(3)
    pos_data.xpos_vocab_factory = lambda data, shorthand: XPOSVocab(data, shorthand, idx=2, sep="+")
    config = tagger.parse_args(["--lang", "ko", "--shorthand", "ko_" + args.scheme,
        "--train_file", str(source / "train.conllu"), "--eval_file", str(source / "dev.conllu"),
        "--wordvec_pretrain_file", str(pretrain), "--save_dir", str(root), "--save_name", "pos.pt",
        "--charlm", "--charlm_shorthand", "ko_" + args.scheme,
        "--charlm_forward_file", str(root / "forward_charlm.pt"),
        "--charlm_backward_file", str(root / "backward_charlm.pt"),
        "--charlm_transform_dim", "125", "--bert_model", args.bert_model, "--bert_finetune",
        "--bert_hidden_layers", "12",
        "--optim", "adamw", "--lr", "0.003", "--bert_learning_rate", str(2e-5 / 0.003),
        "--batch_size", str(args.batch_size), "--word_cutoff", "2", "--augment_nopunct", "0",
        "--seed", str(args.seed), "--device", args.device])
    pretrained = tagger.load_pretrain(config)
    vocab, datasets, _ = tagger.load_training_data(config, pretrained)
    data = datasets[0]
    schedule = [sentence_batches(data, args.seed + epoch, args.batch_size, args.max_tokens) for epoch in range(args.epochs)]
    config["max_steps"] = sum(map(len, schedule))
    from .stanza_bert import stanza_attention
    config["bert_attention_implementation"] = args.bert_attention
    with stanza_attention(args.bert_attention):
        trainer = Trainer(args=config, vocab=vocab, pretrain=pretrained, device=args.device,
                          foundation_cache=FoundationCache())
    bert_parameters = list(trainer.model.bert_model.parameters())
    if not all(p.requires_grad for p in bert_parameters):
        raise ValueError("the Stanza comparison requires full BERT fine-tuning")
    metadata = json.loads((root / "config.json").read_text())
    metadata["bert_revision"] = getattr(trainer.model.bert_model.config, "_commit_hash", None)
    metadata["bert_attention_class"] = type(trainer.model.bert_model.encoder.layer[0].attention.self).__name__
    metadata["trainable_bert_parameters"] = sum(p.numel() for p in bert_parameters)
    metadata["bert_optimizer_learning_rates"] = [g["lr"] for g in trainer.optimizers["bert_optimizer"].param_groups]
    (root / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.scheme, "BERT parameters", metadata["trainable_bert_parameters"],
          "learning rates", metadata["bert_optimizer_learning_rates"], flush=True)
    dev_doc = CoNLL.conll2doc(input_file=str(source / "dev.conllu"))
    dev = pos_data.Dataset(dev_doc, config, pretrained, vocab=vocab, evaluation=True)
    dev_loader = dev.to_loader(batch_sampler=sentence_batches(dev, args.seed, args.batch_size, args.max_tokens))
    start, step, best = 0, 0, -1
    resume = root / "pos-resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        trainer.model.load_state_dict(saved["model"])
        for name, state in saved["optimizers"].items():
            trainer.optimizers[name].load_state_dict(state)
        for name, state in saved["schedulers"].items():
            trainer.schedulers[name].load_state_dict(state)
        start, step, best = saved["epoch"], saved["step"], saved["best"]
        del saved
    for epoch in range(start, args.epochs):
        torch.manual_seed(args.seed + epoch)
        random.seed(args.seed + epoch)
        seen = 0
        train_loader = data.to_loader(batch_sampler=schedule[epoch])
        for batch in train_loader:
            loss = trainer.update(batch)
            if not math.isfinite(loss):
                raise FloatingPointError("non-finite Stanza training loss")
            seen += len(batch[-1])
            step += 1
            if step == 1 or step % 100 == 0:
                print(args.scheme, "Stanza POS epoch", epoch + 1, "step", step, "loss", round(loss, 4), flush=True)
            if args.smoke:
                trainer.save(str(root / "pos-smoke.pt"))
                return
        if seen != len(data):
            raise ValueError("each POS epoch must include every training sentence")
        correct = total = 0
        with torch.inference_mode():
            for batch in dev_loader:
                predicted = trainer.predict(batch)
                # Predictions are unsorted within the batch; batch indices retain source order.
                for index, rows in zip(batch[-1], predicted):
                    reference = dev_doc.sentences[index].words
                    for word, pred in zip(reference, rows):
                        correct += word.xpos == pred[1]
                        total += 1
        score = correct / total
        if score > best:
            best = score
            trainer.save(str(root / "pos.pt"))
        atomic_save(resume, {"model": trainer.model.state_dict(),
            "optimizers": {k: v.state_dict() for k, v in trainer.optimizers.items()},
            "schedulers": {k: v.state_dict() for k, v in trainer.schedulers.items()},
            "epoch": epoch + 1, "step": step, "best": best})
        print(args.scheme, "completed POS epoch", epoch + 1, "dev native-tag sequence accuracy", score, flush=True)
    (root / "pos-training.json").write_text(json.dumps({"epochs": args.epochs, "steps": step,
        "training_sentences_per_epoch": len(data), "bert_finetune": True,
        "checkpoint_selection": "development native XPOS sequence accuracy (internal POS training diagnostic)",
        "best_dev_tag_sequence": best}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=("sejong", "kaist", "penn"), required=True)
    parser.add_argument("--stage", choices=("tokenize", "charlm", "lemma", "pos", "aux", "all"), default="all")
    parser.add_argument("--data", type=Path, default=Path(".data/neural"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--bert-model", default=BERT)
    parser.add_argument("--bert-attention", choices=("default", "eager", "sdpa"), default="default",
                        help="use eager for stable gradients on fully padded long-sentence windows in older PyTorch")
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import torch
    os.environ["K_NLP_CUDA_FRACTION"] = str(args.memory_fraction)
    os.environ["K_NLP_TRAIN_DEVICE"] = args.device
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, torch.device(args.device))
    source, root, pretrain, meta = settings(args)
    stages = ("charlm", "lemma", "tokenize") if args.stage == "aux" else (
             ("charlm", "lemma", "tokenize", "pos") if args.stage == "all" else (args.stage,))
    for stage in stages:
        if stage == "pos":
            pos(args, source, root, pretrain)
        else:
            globals()[stage if stage != "tokenize" else "tokenizer"](args, source, root)


if __name__ == "__main__":
    main()
