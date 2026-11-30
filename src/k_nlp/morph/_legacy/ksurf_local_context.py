"""Trainable local context scores for the K-SURF candidate ranker."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import math


WINDOW = 1
PREDICATE = {"VV", "VA", "VX", "VCP", "VCN", "XSV", "XSA"}
IGNORED = {"SF", "SP", "SS", "SE", "SO", "SW"}
CONNECTIVE = {"EC", "ETM", "EF", "ETN", "EP"}


@lru_cache(maxsize=32768)
def signature(analysis):
    body = tuple(pair for pair in analysis if pair[1] not in IGNORED)
    if not body:
        return ("", "symbol", "symbol", 0)
    predicates = [pair for pair in body if pair[1] in PREDICATE]
    head, role = predicates[-1] if predicates else next(
        (pair for pair in body if pair[1] != "XPN"), body[0]
    )
    lexical = sum(tag not in CONNECTIVE and not tag.startswith("J") and tag not in {"XPN", "XSN"}
                  for _, tag in body)
    return (head, role, body[-1][1], min(lexical, 3))


@lru_cache(maxsize=32768)
def boundary(analysis, previous):
    ordered = reversed(analysis) if previous else iter(analysis)
    return next((pair for pair in ordered if pair[1] not in IGNORED), ("", "?"))


def window_events(surfaces, provisional, index, common_words, window=WINDOW):
    general = []
    adjacent = []
    for offset in range(-window, window + 1):
        if not offset:
            continue
        j = index + offset
        prefix = str(offset)
        if not 0 <= j < len(surfaces):
            cues = [prefix + ":edge"]
        else:
            analysis = provisional[j]
            surface = surfaces[j]
            form, tag = boundary(analysis, offset < 0)
            _, role, _, _ = signature(analysis)
            edge = surface[-1:] if offset < 0 else surface[:1]
            cues = [prefix + ":pos=" + tag, prefix + ":head=" + role, prefix + ":char=" + edge]
            if abs(offset) == 1:
                if tag in CONNECTIVE or tag.startswith("J") or tag == "NNB":
                    cues.append(prefix + ":morph=" + form + "/" + tag)
                if surface in common_words:
                    cues.append(prefix + ":word=" + surface)
        general.extend(cues)
        if abs(offset) == 1:
            adjacent.extend(cues)
    return tuple(general), tuple(adjacent)


def feature_keys(candidate_signature, events, common_heads):
    head, role, ending, lexical = candidate_signature
    general, adjacent = events
    role_key = "role|" + role + "|"
    shape_key = f"shape|{role}|{ending}|{lexical}|"
    yield from (role_key + cue for cue in general)
    yield from (shape_key + cue for cue in adjacent)
    if head in common_heads:
        head_key = f"head|{head}|{role}|"
        yield from (head_key + cue for cue in adjacent)


class LocalContext:
    def __init__(self, weights, common_words, common_heads, summary):
        self.weights = weights
        self.common_words = frozenset(common_words)
        self.common_heads = frozenset(common_heads)
        self.summary = summary
        self.window = summary["window"]
        if not isinstance(self.window, int) or self.window < 1:
            raise ValueError("invalid local context window")

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            artifact = json.load(stream)
        return cls(**artifact)

    def rerank(self, pool, surfaces, provisional, index):
        if len(pool) < 2:
            return pool
        attested = tuple(c for c in pool if c.count)
        eligible = attested or pool
        if len(eligible) < 2:
            return pool
        events = window_events(surfaces, provisional, index, self.common_words, self.window)
        score_by_signature = {}

        def key(candidate):
            sig = signature(candidate.analysis)
            if sig[0] not in self.common_heads:
                sig = ("", *sig[1:])
            if sig not in score_by_signature:
                score_by_signature[sig] = sum(self.weights.get(feature, 0.0)
                                              for feature in feature_keys(sig, events, self.common_heads))
            local = score_by_signature[sig]
            # The classifier trains against attested alternatives. Back off
            # toward the chart score when the surface has no attested prior.
            score = math.log(candidate.count + 0.5) + local if attested else candidate.log_score + 0.25 * local
            return score, candidate.analysis

        ranked = tuple(sorted(eligible, key=key, reverse=True))
        return ranked + tuple(c for c in pool if not c.count) if attested else ranked


class ContextTrainer:
    """Fit conditional probabilities with the frozen corpus counts as priors."""

    def __init__(self, common_words, common_heads):
        self.common_words, self.common_heads = common_words, common_heads
        self.weights = defaultdict(float)
        self.squares = defaultdict(float)

    def update(self, candidates, gold, events):
        features = [tuple(feature_keys(signature(candidate), events, self.common_heads)) for candidate in candidates]
        logits = [math.log(candidates[analysis] - (analysis == gold) + 0.5)
                  + sum(self.weights.get(feature, 0.0) for feature in keys)
                  for analysis, keys in zip(candidates, features)]
        maximum = max(logits)
        scores = [math.exp(score - maximum) for score in logits]
        total = sum(scores)
        gradient = defaultdict(float)
        for analysis, keys, score in zip(candidates, features, scores):
            update = (analysis == gold) - score / total
            for key in keys:
                gradient[key] += update
        for key, grad in gradient.items():
            if abs(grad) < 1e-12:
                continue
            grad -= 0.001 * self.weights[key]
            self.squares[key] += grad * grad
            self.weights[key] += 0.08 * grad / math.sqrt(1 + self.squares[key])


def lookup_from_model(model):
    return {
        surface: {tuple(map(tuple, entry["analysis"])): entry["count"] for entry in entries}
        for surface, entries in model["surface_analyses"].items()
    }


def outside_document_lookup(lookup, rows):
    """Use other dev documents to approximate predicted neighbor analyses."""
    local = defaultdict(Counter)
    for row in rows:
        local[row.surface][row.analysis] += 1
    provisional = {}
    for surface, counts in local.items():
        best_count, best_analysis = max(
            (count - counts[analysis], analysis) for analysis, count in lookup[surface].items()
        )
        provisional[surface] = best_analysis if best_count > 0 else ()
    return provisional
