"""Dev-trained local and contextual reranking of verified jamo candidates."""

from collections import defaultdict
from functools import lru_cache
import gzip
import json
import math

from .ksurf_jamo_analyzer import PUNCT, jamo_key, projected_upos
from .ksurf_local_context import feature_keys, signature, window_events

WINDOW = 2
SHORTLIST = 12


@lru_cache(maxsize=32768)
def lexical_surface(surface):
    return surface.strip(".,!?;:'\"()[]{}…“”‘’。！？")


class CandidateFeatures:
    def __init__(self, morph_counts, heads):
        self.frequent_morphemes = frozenset(pair for pair,n in morph_counts.items() if n >= 12)
        self.heads = frozenset(heads)

    @lru_cache(maxsize=65536)
    def local(self, surface, analysis, guess, guessed):
        body = tuple(pair for pair in analysis if pair[1] not in PUNCT) or analysis
        form, role, tail, lexical = signature(analysis)
        first = body[0][1]
        tags = tuple(tag for _,tag in body)
        shape = "+".join(tags)
        word = lexical_surface(surface)
        key = jamo_key(word)
        canonical = jamo_key("".join(morph for morph,_ in body))
        length_gap = min(4, max(-4, len(canonical)-len(key)))
        size = min(5, len(tags))
        features = [
            f"shape|{shape}", f"head|{role}", f"tail|{tail}", f"first|{first}",
            f"size|{size}|{min(8,len(word))}", f"size_head|{size}|{role}",
            f"lexical|{lexical}|{role}", f"upos|{guess}|{projected_upos(analysis)}",
            f"guessed|{guessed}|{role}", f"length_gap|{length_gap}|{role}",
            f"literal|{canonical==key}|{role}", f"first_end|{first}|{tail}",
        ]
        if form:
            head = jamo_key(form)
            features.append(f"visible_head|{key.startswith(head)}|{role}")
            features.append(f"head_size|{min(6,len(form))}|{role}")
        for left,right in zip(tags,tags[1:]):
            features.append(f"tag_pair|{left}|{right}")
        for morph,tag in body:
            if (morph,tag) in self.frequent_morphemes:
                features.append(f"morpheme|{morph}|{tag}")
        for width in (1,2):
            if len(word) > width:
                features.append(f"ending_cue|{word[-width:]}|{tail}")
                features.append(f"initial_cue|{word[:width]}|{role}")
        return tuple(dict.fromkeys(features))

    def context(self, analysis, events):
        return tuple("context|" + key for key in feature_keys(signature(analysis), events, self.heads))


def base_score(candidate, prior):
    return candidate.log_score + 0.27 * prior.get(projected_upos(candidate.analysis), -5.0)


class LinearReranker:
    def __init__(self, features, weights, *, contextual):
        self.features = features
        self.weights = weights
        self.contextual = contextual
        self.weight_scale = 1.0

    def rerank(self, surfaces, priors, pools):
        fronts = self.scored_fronts(surfaces,priors,pools)
        return tuple(tuple(candidate for candidate,_ in front) + pool[SHORTLIST:]
                     for front,pool in zip(fronts,pools))

    def scored_fronts(self, surfaces, priors, pools):
        neighbours = tuple(pool[0].analysis if pool else () for pool in pools)
        result = []
        weights = self.weights
        for index,(surface,(guess,prior),pool) in enumerate(zip(surfaces,priors,pools)):
            if len(pool) < 2:
                result.append(tuple((candidate,0.0) for candidate in pool))
                continue
            events = window_events(surfaces,neighbours,index,(),WINDOW) if self.contextual else None
            context_scores = {}
            def score_candidate(candidate):
                analysis = candidate.analysis
                local = self.features.local(surface,analysis,guess,candidate.guessed)
                learned = sum(weights.get(feature,0.0) for feature in local)
                base = base_score(candidate,prior)
                if events is not None:
                    sig = signature(analysis)
                    if sig not in context_scores:
                        context_scores[sig] = sum(weights.get(feature,0.0)
                                                  for feature in self.features.context(analysis,events))
                    if self.weight_scale == 1.0:
                        return base + learned + context_scores[sig]
                    learned += context_scores[sig]
                return base + self.weight_scale * learned
            # The short list bounds ranking time. Other verified candidates
            # remain visible to downstream consumers and coverage scoring.
            scored = [(candidate,score_candidate(candidate)) for candidate in pool[:SHORTLIST]]
            front = tuple(sorted(scored,key=lambda row:(row[1],row[0].analysis),reverse=True))
            result.append(front)
        return tuple(result)


class PairwiseTrainer:
    def __init__(self):
        self.weights = defaultdict(float)
        self.accumulators = defaultdict(float)

    def update(self, rows, gold_index):
        gold_score,gold_features = rows[gold_index]
        weights = self.weights
        def score(row):
            baseline,features = row
            return baseline + sum(weights.get(feature,0.0) for feature in features)
        wrong_index = max((i for i in range(len(rows)) if i != gold_index), key=lambda i: score(rows[i]))
        wrong_score,wrong_features = rows[wrong_index]
        gold_set = set(gold_features)
        wrong_set = set(wrong_features)
        increase = gold_set - wrong_set
        decrease = wrong_set - gold_set
        margin = gold_score - wrong_score + sum(weights.get(key,0.0) for key in increase)
        margin -= sum(weights.get(key,0.0) for key in decrease)
        step = 1 / (1 + math.exp(max(-30.0,min(30.0,margin))))
        for keys,direction in ((increase,1),(decrease,-1)):
            for key in keys:
                grad = direction * step - 0.001 * weights[key]
                self.accumulators[key] += grad * grad
                weights[key] += 0.12 * grad / math.sqrt(1 + self.accumulators[key])


def save_models(path, local, context, summary):
    with gzip.open(path,"wt",encoding="utf-8") as stream:
        json.dump({"summary":summary,"local":dict(local.weights),"context":dict(context.weights)},
                  stream,ensure_ascii=False,separators=(",",":"))


def load_reranker(path, morph_counts, *, contextual=True):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        saved = json.load(stream)
    features = CandidateFeatures(morph_counts,saved["summary"]["common_heads"])
    return LinearReranker(features,saved["context" if contextual else "local"],contextual=contextual)
