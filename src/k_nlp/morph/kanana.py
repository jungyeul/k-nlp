"""Neural scores for the frozen symbolic candidate set."""

from contextlib import nullcontext
from pathlib import Path
import json
import math
import os

from .neural_data import MAX_SLOTS, chunk_ranges, word_edits
from .model import NativeBridge, MorphModel, TokenAnalysis, load_json
from ._legacy.ksurf_jamo_context import SHORTLIST

MODEL = "kakaocorp/kanana-nano-2.1b-base"
REVISION = "3d1ace1214dbebf52b9d2cd6f18b78857194d72b"
UNSEEN_LOG_PROB = -12.0


def symbolic_options(model, surfaces):
    if getattr(model, "legacy", None) is not None:
        # Preserve the Sejong shortlist and scores used for neural calibration.
        surfaces, priors, pools = model.chart.proposal_pools(surfaces)
        fronts = model.legacy.scored_fronts(surfaces, priors, pools)
        ranked = [tuple(candidate for candidate, _ in front) + pool[SHORTLIST:]
                  for front, pool in zip(fronts, pools)]
        decisions = model.chart.select_sentence(surfaces, ranked)
        result = []
        for front, decision in zip(fronts, decisions):
            chosen = decision.choice.analysis if decision.choice else ()
            scores = {candidate.analysis: score for candidate, score in front}
            options = [(chosen, max(scores.values(), default=0.0))]
            options.extend((analysis, score) for analysis, score in scores.items() if analysis != chosen)
            result.append(tuple(options))
        return tuple(surfaces), tuple(result)
    surfaces, priors, pools = model.proposals(surfaces)
    features = tuple(model.features_for(surfaces, priors, pools))
    values_by_word = [{c.analysis: c.score + model.scale * sum(model.weights.get(key, 0) for key in keys)
                       for c, keys in zip(pool, group)} for pool, group in zip(pools, features)]
    ranked = model.ranked(surfaces, priors, pools)
    chosen = tuple(model.choose(surfaces, ranked))
    result = []
    for pool, winner, values in zip(ranked, chosen, values_by_word):
        options = [winner] + [c for c in pool if c != winner] if winner else list(pool)
        if options:
            best = max(values[c.analysis] for c in options)
            result.append(tuple((c.analysis, best + 1e-6 if c == winner else values[c.analysis]) for c in options))
        else:
            result.append(())
    return tuple(surfaces), tuple(result)


def choose_candidate(options, scores, weights):
    if not options:
        return ()
    if len(options) == 1:
        return options[0][0]
    symbolic, edit, tag = weights
    index = max(range(len(options)), key=lambda i: symbolic * options[i][1]
                + edit * scores[i][0] + tag * scores[i][1])
    return options[index][0]


class KananaScorer:
    def __init__(self, directory, device=None):
        import torch
        from transformers import AutoTokenizer
        from huggingface_hub import snapshot_download
        from .kanana_network import NeuralAnalyzer
        self.directory = Path(directory)
        self.info = json.loads((self.directory / "config.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        folder = snapshot_download(self.info["model"], revision=self.info["revision"], local_files_only=os.getenv("K_NLP_OFFLINE", "0") == "1")
        adapter = torch.load(self.directory / "adapter.pt", map_location="cpu", weights_only=True)
        self.edits, self.tags = adapter["edits"], adapter["tags"]
        self.action_ids = {value: i for i, value in enumerate(self.edits)}
        self.tag_ids = {value: i for i, value in enumerate(self.tags)}
        self.tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True)
        self.model = NeuralAnalyzer(folder, len(self.edits), len(self.tags)).to(self.device)
        expected = {name for name, p in self.model.named_parameters() if p.requires_grad}
        if expected != set(adapter["trainable"]):
            raise ValueError("Kanana adapter does not match the selected architecture")
        self.model.load_state_dict(adapter["trainable"], strict=False)
        if self.device.type == "cpu":
            self.model.float()
        self.model.eval()

    def autocast(self):
        import torch
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()

    def score(self, surfaces, options):
        return self.score_many([(surfaces, options)])[0]

    def score_many(self, requests):
        import torch
        from .kanana_network import prepare_record, make_batch
        records = [(words, *prepare_record(words, self.tokenizer)) for words, _ in requests]
        queries_e, queries_t = [], []
        penalties_e, penalties_t, lengths_e, lengths_t = [], [], [], []
        layout = []
        for batch, (words, groups) in enumerate(requests):
            offset = 0
            shape = []
            for word, options in zip(words, groups):
                shape.append(len(options))
                for analysis, _ in options:
                    aligned = word_edits(word, analysis)
                    destination = len(lengths_e)
                    penalties_e.append(0)
                    penalties_t.append(0)
                    lengths_e.append(len(word))
                    lengths_t.append(max(1, sum(len(slots) for _, slots in aligned)))
                    for i, (action, slots) in enumerate(aligned, offset):
                        if action in self.action_ids:
                            queries_e.append((destination, batch, i, self.action_ids[action]))
                        else:
                            penalties_e[-1] += 1
                        for j, tag in enumerate(slots):
                            if j < MAX_SLOTS and tag in self.tag_ids:
                                queries_t.append((destination, batch, i, j, self.tag_ids[tag]))
                            else:
                                penalties_t[-1] += 1
                offset += len(word)
            layout.append(shape)
        if not lengths_e:
            return [[[] for _ in words] for words, _ in requests]
        def gather(log_probs, queries, penalties, lengths):
            sums = torch.tensor(penalties, device=self.device, dtype=torch.float32) * UNSEEN_LOG_PROB
            if queries:
                dest, *indices = torch.tensor(queries, device=self.device).T
                sums.index_add_(0, dest, log_probs[tuple(indices)])
            return sums / torch.tensor(lengths, device=self.device)
        inputs = make_batch(records, self.device, self.tokenizer.pad_token_id or 0, False)
        with torch.inference_mode(), self.autocast():
            edits, tags = self.model(*inputs)
            es = gather(edits.float().log_softmax(-1), queries_e, penalties_e, lengths_e)
            ts = gather(tags.float().log_softmax(-1), queries_t, penalties_t, lengths_t)
            combined = torch.stack((es, ts), dim=-1)
            if not torch.isfinite(combined).all():
                raise FloatingPointError("non-finite Kanana candidate scores")
            values = iter(combined.cpu().tolist())
        return [[[next(values) for _ in range(n)] for n in shape] for shape in layout]


class HybridModel:
    def __init__(self, scheme, models, device=None):
        self.scheme = scheme
        root = Path(models)
        self.symbolic = MorphModel(root / scheme)
        self.bridge = self.symbolic.bridge
        self.scorer = KananaScorer(root / "kanana" / scheme, device)
        if self.scorer.info["scheme"] != scheme:
            raise ValueError("Kanana checkpoint tag inventory differs from the requested scheme")
        self.weights = json.loads((root / "kanana" / scheme / "calibration.json").read_text())["weights"]

    def analyze(self, surfaces):
        surfaces, options = symbolic_options(self.symbolic, surfaces)
        results = []
        for start, end in chunk_ranges(surfaces):
            scores = self.scorer.score(surfaces[start:end], options[start:end])
            for word, group, score in zip(surfaces[start:end], options[start:end], scores):
                analysis = choose_candidate(group, score, self.weights)
                results.append(TokenAnalysis(word, analysis, candidates=tuple(a for a, _ in group)))
        return tuple(results)
