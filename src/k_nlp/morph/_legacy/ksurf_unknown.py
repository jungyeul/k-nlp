"""Bounded guesses for unseen Hangul noun stems, learned from Sejong types."""

from collections import Counter
from functools import lru_cache
import math
import re


HANGUL_PREFIX = re.compile(r"[가-힣]+")
NOMINAL_TAGS = ("NNG", "NNP")
PUNCTUATION = {"SF", "SP", "SS", "SE", "SO", "SW"}
TITLES = {("씨", "NNB"), ("님", "XSN"), ("군", "NNB"), ("양", "NNB")}
PAIRED_PARTICLES = {
    ("은", "JX"): "closed", ("는", "JX"): "open",
    ("을", "JKO"): "closed", ("를", "JKO"): "open",
    ("이", "JKS"): "closed", ("가", "JKS"): "open",
    ("이", "JKC"): "closed", ("가", "JKC"): "open",
    ("과", "JC"): "closed", ("와", "JC"): "open",
    ("으로", "JKB"): "closed_except_l", ("로", "JKB"): "open_or_l",
}


def spelling_features(word):
    yield "length", str(min(len(word), 6))
    yield "first", word[0]
    yield "last", word[-1]
    for char in word[1:-1]:
        yield "middle", char


class NominalGuesser:
    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.types = Counter()
        totals = Counter()
        hapaxes = Counter()
        self.features = {tag: Counter() for tag in NOMINAL_TAGS}
        self.feature_totals = {tag: Counter() for tag in NOMINAL_TAGS}
        for (word, tag), count in analyzer.counts.items():
            if tag not in NOMINAL_TAGS or not HANGUL_PREFIX.fullmatch(word):
                continue
            self.types[tag] += 1
            totals[tag] += count
            hapaxes[tag] += count == 1
            for key, value in spelling_features(word):
                self.features[tag][key, value] += 1
                self.feature_totals[tag][key] += 1
        # Spread each tag's estimated unseen mass across as many types as
        # were observed, using the same emission scaling as the chart.
        self.emissions = {
            tag: 0.5 * math.log((hapaxes[tag] + 1) / ((totals[tag] + 1) * (self.types[tag] + 1)))
            for tag in NOMINAL_TAGS
        }

    @lru_cache(maxsize=32768)
    def name_probability(self, word):
        log_odds = math.log((self.types["NNP"] + 1) / (self.types["NNG"] + 1))
        for key, value in spelling_features(word):
            noun = self.features["NNG"][key, value]
            name = self.features["NNP"][key, value]
            noun_total = self.feature_totals["NNG"][key]
            name_total = self.feature_totals["NNP"][key]
            pooled = (noun + name + 1) / (noun_total + name_total + 1)
            p_noun = (noun + 50 * pooled) / (noun_total + 50)
            p_name = (name + 50 * pooled) / (name_total + 50)
            log_odds += math.log(p_name / p_noun)
        return 1 / (1 + math.exp(-log_odds))

    def _particle_fits(self, previous, particle):
        restriction = PAIRED_PARTICLES.get(particle)
        if restriction is None:
            return True
        coda = self.analyzer.decompose(previous[-1])[2]
        return {
            "closed": coda != " ", "open": coda == " ",
            "closed_except_l": coda not in {" ", "ㄹ"}, "open_or_l": coda in {" ", "ㄹ"},
        }[restriction]

    def _tails(self, surface, start, previous, path=()):
        if start == len(surface):
            yield path
            return
        if len(path) >= 4:
            return
        last = path[-1][1] if path else ""
        for end, edge in self.analyzer.direct.matches(surface, start):
            pair = edge.analysis[0]
            form, tag = pair
            if tag.startswith("J"):
                if last in PUNCTUATION or not self._particle_fits(previous, pair):
                    continue
            elif tag not in PUNCTUATION and (path or pair not in TITLES):
                continue
            yield from self._tails(surface, end, surface[start:end], path + (pair,))

    def _score(self, analysis):
        score = self.emissions[analysis[0][1]]
        previous = "<START>"
        for index, pair in enumerate(analysis):
            current = pair[1]
            transition = self.analyzer.log_transitions.get((previous, current))
            if transition is None:
                return None
            score += transition
            if index:
                score += self.analyzer.emissions[pair]
            previous = current
        ending = self.analyzer.log_transitions.get((previous, "<END>"))
        if ending is None:
            return None
        return (score + ending) / (len(analysis) + 1)

    def propose(self, surface, existing):
        prefix = HANGUL_PREFIX.match(surface)
        if prefix is None:
            return ()
        simple_scores = [candidate.log_score for candidate in existing if sum(
            tag in {"NNG", "NNP", "NNB", "NP", "VV", "VA", "VX", "VCP", "XSV", "XSA", "MAG", "MM"}
            for _, tag in candidate.analysis
        ) <= 1]
        ceiling = max(simple_scores) - 0.75 if simple_scores else math.inf
        guesses = {}
        for end in range(2, min(prefix.end(), 6) + 1):
            stem = surface[:end]
            if self.analyzer.by_form.get(stem):
                continue
            name = self.name_probability(stem)
            for tail in self._tails(surface, end, stem):
                nominal_marker = any(pair[1].startswith("J") or pair in TITLES for pair in tail)
                if not nominal_marker and existing and (simple_scores or name < 0.75):
                    continue
                licensed = []
                for tag, probability in (("NNP", name), ("NNG", 1 - name)):
                    analysis = ((stem, tag),) + tail
                    score = self._score(analysis)
                    if score is not None:
                        licensed.append((analysis, score, probability))
                if not licensed:
                    continue
                # Score the nominal boundary separately from the choice of
                # noun tag. POS transition frequency already shapes the
                # boundary score, so let spelling decide NNP versus NNG.
                penalty = 0.15 if nominal_marker else 0.5
                base = min(max(score for _, score, _ in licensed) - penalty, ceiling)
                for analysis, _, probability in licensed:
                    guesses[analysis] = base + 0.75 * math.log(max(probability, 0.01))
        return tuple(sorted(guesses.items(), key=lambda item: (item[1], item[0]), reverse=True)[:8])
