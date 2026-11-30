"""Rules-first Korean analysis over jamo, with a dev-only eojeol UPOS prior."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
import re
import unicodedata

from .ksurf_analyzer import Analyzer, Candidate, Decision, END, ENDINGS, NUMBER, PrefixIndex, START, STEMS

PUNCT = {"SF", "SP", "SS", "SE", "SO", "SW"}
CONTENT = {
    "NNG": "NOUN", "NNB": "NOUN", "XR": "NOUN", "XSN": "NOUN", "SL": "X", "SH": "X",
    "NNP": "PROPN", "NP": "PRON", "NR": "NUM", "SN": "NUM", "MM": "DET",
    "MAG": "ADV", "MAJ": "CCONJ", "IC": "INTJ", "NA": "X",
    "VV": "VERB", "VA": "ADJ", "VX": "AUX", "VCP": "VERB", "VCN": "ADJ",
    "XSV": "VERB", "XSA": "ADJ",
}
PREDICATE = {"VV", "VA", "VX", "VCP", "VCN", "XSV", "XSA"}
PARTICLES = {"JKS", "JKC", "JKG", "JKO", "JKB", "JKV", "JKQ", "JC", "JX"}
PREDICATIVE_UPOS = {"VERB", "ADJ", "AUX"}
NOMINAL_UPOS = {"NOUN", "PROPN", "PRON", "NUM", "X"}
NOMINAL_HOSTS = {"NNG", "NNP", "NNB", "NP", "NR", "SN", "XR", "XSN", "SL", "SH"}
FOREIGN = re.compile(r"[A-Za-z]+|[一-龯]+")
LEADS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
CODAS = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
MODERN_JAMO = str.maketrans({
    **{chr(0x1100+i): c for i,c in enumerate(LEADS)},
    **{chr(0x1161+i): c for i,c in enumerate(VOWELS)},
    **{chr(0x11A7+i): c for i,c in enumerate(CODAS) if i},
})


def normalize(text):
    return unicodedata.normalize("NFC", text).translate(MODERN_JAMO)


@lru_cache(maxsize=8192)
def letters(char):
    if "가" <= char <= "힣":
        lead, rest = divmod(ord(char) - 0xAC00, 588)
        vowel, coda = divmod(rest, 28)
        return LEADS[lead] + VOWELS[vowel] + (CODAS[coda] if coda else "")
    return char.translate(MODERN_JAMO)


def jamo_key(text):
    return "".join(map(letters, text))


def is_punctuation(char):
    return unicodedata.category(char).startswith("P")


@lru_cache(maxsize=65536)
def projected_upos(analysis):
    """Approximate eojeol UPOS from Sejong tags for dev supervision and scoring."""
    tagged = tuple(tag for _, tag in analysis if tag not in PUNCT)
    if not tagged:
        return "SYM" if any(tag in {"SO", "SW"} for _, tag in analysis) else "PUNCT"
    derivation = next((tag for tag in reversed(tagged) if tag in {"XSV", "XSA", "XSN"}), None)
    predicate = next((tag for tag in tagged if tag in PREDICATE - {"VX"}), None)
    if predicate in {"VCP", "VCN"} and derivation == "XSN":
        return CONTENT[predicate]
    if predicate is not None and (derivation not in {"XSV", "XSA"} or predicate in {"VV", "VA"}):
        return CONTENT[predicate]
    if derivation is not None:
        return CONTENT[derivation]
    head = next((tag for tag in tagged if tag in CONTENT), None)
    return CONTENT[head] if head else "ADP" if any(tag in PARTICLES for tag in tagged) else "X"


@lru_cache(maxsize=65536)
def form_features(surface):
    word = surface.strip("".join(c for c in surface if is_punctuation(c)))
    if not word:
        return (("all-punctuation",),)
    first, last = word[0], word[-1]
    shape = ("shape", unicodedata.category(first), "가" <= first <= "힣",
             "가" <= last <= "힣", min(len(word), 5), len(word) != len(surface))
    tail = letters(last)
    features = [shape, ("last-jamo", tail[-1]), ("onset", letters(first)[0])]
    # The model does not store complete spellings with analyses or UPOS.
    features.extend(("suffix", word[-n:]) for n in (1, 2, 3) if n < len(word))
    features.extend(("prefix", word[:n]) for n in (1, 2) if n < len(word))
    return tuple(features)


class UPOSGuesser:
    """Smoothed suffix evidence plus the independently guessed labels at ±2."""

    def __init__(self, priors, form, context):
        self.priors = Counter(priors)
        self.labels = tuple(sorted(priors))
        total = sum(self.priors.values())
        self.prior = {label: (self.priors[label] + 1) / (total + len(self.labels)) for label in self.labels}
        self.form = form
        self.context = context

    @classmethod
    def fit(cls, sentence_factory):
        priors = Counter()
        form = defaultdict(Counter)
        for rows in sentence_factory():
            for row in rows:
                label = projected_upos(row.analysis)
                priors[label] += 1
                for feature in form_features(row.surface):
                    form[feature][label] += 1
        model = cls(priors, dict(form), {})
        context = defaultdict(Counter)
        for rows in sentence_factory():
            preliminary = tuple(model.guess_form(row.surface)[0][0] for row in rows)
            for i, row in enumerate(rows):
                label = projected_upos(row.analysis)
                for event in model.events(preliminary, i):
                    context[event][label] += 1
        model.context = dict(context)
        return model

    def evidence(self, counts, smoothing):
        total = sum(counts.values())
        return {label: math.log((counts.get(label, 0) + smoothing * self.prior[label])
                                / ((total + smoothing) * self.prior[label])) for label in self.labels}

    @lru_cache(maxsize=65536)
    def guess_form(self, surface):
        scores = {label: math.log(p) for label,p in self.prior.items()}
        for feature in form_features(surface):
            counts = self.form.get(feature)
            if not counts or sum(counts.values()) < 3:
                continue
            evidence = self.evidence(counts, 16)
            weight = 0.62 if feature[0] in {"suffix", "shape", "all-punctuation"} else 0.26
            for label in self.labels:
                scores[label] += weight * evidence[label]
        return tuple(sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])))

    @staticmethod
    def events(preliminary, i):
        for offset in (-2, -1, 1, 2):
            j = i + offset
            yield offset, preliminary[j] if 0 <= j < len(preliminary) else "<BOUNDARY>"

    @lru_cache(maxsize=256)
    def context_evidence(self, event):
        return self.evidence(self.context.get(event, {}), 30)

    def guess_sentence(self, surfaces):
        base = tuple(self.guess_form(surface) for surface in surfaces)
        preliminary = tuple(scores[0][0] for scores in base)
        for i, uncontextual in enumerate(base):
            scores = dict(uncontextual)
            for event in self.events(preliminary, i):
                weight = 0.38 if abs(event[0]) == 1 else 0.20
                for label,value in self.context_evidence(event).items():
                    scores[label] += weight * value
            best = max(scores, key=scores.get)
            yield best, {label: max(-5.0, value - scores[best]) for label,value in scores.items()}


@dataclass(frozen=True)
class ChartArc:
    end: int
    analysis: tuple
    variant: bool = False
    next_stem: str = ""
    guessed: bool = False


class FunctionalGuesser:
    """Propose unattested ending and particle pairs from dev subparts."""

    def __init__(self, counts):
        self.observed = counts
        self.endings = defaultdict(Counter)
        self.particles = defaultdict(Counter)
        self.ending_tails = defaultdict(Counter)
        for (form, tag), count in counts.items():
            if tag in PARTICLES:
                self.particles[form][tag] = count
            elif tag in ENDINGS:
                self.endings[form][tag] = count
                for width in range(1, min(len(form), 3) + 1):
                    self.ending_tails[form[-width:]][tag] += min(count, 24)

    def ending_tags(self, form, sentence_final):
        evidence = Counter()
        for cut in range(1, len(form)):
            prefix, tail = form[:cut], form[cut:]
            if (prefix in self.endings or form in self.endings
                    or prefix in {"으", "ㄴ", "ㄹ", "ㅁ", "ㅂ"}):
                for tag, count in self.ending_tails.get(tail, {}).items():
                    if tag != "EP":
                        evidence[tag] += len(tail) * count
        if sentence_final and evidence["EF"]:
            evidence["EF"] *= 2
        return evidence

    def particle_tags(self, form):
        evidence = Counter()
        for cut in range(1, len(form)):
            if form[:cut] in self.particles or form in self.particles:
                for tag, count in self.particles.get(form[cut:], {}).items():
                    evidence[tag] += count
        return evidence

    def arcs(self, surface, offsets, upos):
        if upos not in PREDICATIVE_UPOS and upos not in NOMINAL_UPOS:
            return {}
        end = len(surface)
        while end and unicodedata.category(surface[end - 1])[0] in {"P", "S"}:
            end -= 1
        if not end or not "가" <= surface[end - 1] <= "힣":
            return {}
        sentence_final = any(char in ".!?。！？" for char in surface[end:])
        arcs = {}
        for index in range(end - 1, max(-1, end - 6), -1):
            char = surface[index]
            if not "가" <= char <= "힣":
                break
            possibilities = [(offsets[index], surface[index:end])]
            if index + 1 < end and len(letters(char)) == 3:
                possibilities.append((offsets[index + 1] - 1, letters(char)[-1] + surface[index + 1:end]))
            for start, form in possibilities:
                evidence = (self.ending_tags(form, sentence_final) if upos in PREDICATIVE_UPOS
                            else self.particle_tags(form))
                proposed = [(tag, score) for tag, score in evidence.items()
                            if (form, tag) not in self.observed and score > 0]
                if proposed:
                    ordered = sorted(proposed, key=lambda item: (-item[1], item[0]))
                    arcs[start] = tuple(
                        ChartArc(offsets[end], ((form, tag),), guessed=True) for tag, _ in ordered[:2]
                    )
        return arcs


class JamoAnalyzer(Analyzer):
    """Generate tagged analyses with local inverse rules and productive guesses."""

    def __init__(self, count_model, ksurf_path, upos, beam=36):
        super().__init__(count_model, ksurf_path, beam=beam)
        from ksurf.rules.jamo import compose

        self.compose = compose
        self.upos = upos
        self.functional_guesser = FunctionalGuesser(self.counts)
        self.direct = self.as_jamo_index(self.direct)
        self.inverse = self.as_jamo_index(self.inverse)
        self.templates = self.as_jamo_index(self.templates)
        self.tails = {head: self.as_jamo_index(index) for head,index in self.tails.items()}
        self.guessable = {
            "VERB": ("VV","VA"), "ADJ": ("VA","VV"), "AUX": ("VV","VA"),
        }
        # Unseen tag adjacencies get a finite score so rare valid sequences
        # can survive. Bound start/end and function chaining through evidence.
        self.backoff = {left: math.log(0.12 / (sum(rights.values()) + 1))
                        for left,rights in self.transitions.items()}
        self.guessed_emissions = {"NNG": -5.3, "NNP": -5.4, "VV": -6.3, "VA": -6.8,
                                  "SL": -4.6, "SH": -4.9, "SN": -3.9}

    @staticmethod
    def as_jamo_index(index):
        converted = PrefixIndex()
        for text, entries in index.entries.items():
            key = jamo_key(text)
            converted.entries[key].update(entries)
            converted.lengths[key[0]].add(len(key))
        return converted

    def arcs(self, key, start, internal):
        for index in (self.direct, self.inverse):
            for end, edge in index.matches(key, start):
                yield ChartArc(end, edge.analysis, edge.variant or internal, edge.next_stem)
        for end,(stem,head) in self.templates.matches(key, start):
            for ending in self.empty_tails.get(head, ()):
                yield ChartArc(end, (stem,ending), internal)
            if end < len(key) and head in self.tails:
                for final,ending in self.tails[head].matches(key, end):
                    yield ChartArc(final, (stem,ending), internal)

    def lexical_guesses(self, surface, key, start, char_index, ends, arcs_by_start, upos):
        number = NUMBER.match(surface, char_index)
        if number:
            yield ChartArc(ends[number.end()], ((number[0],"SN"),), guessed=(number[0],"SN") not in self.counts)
        foreign = FOREIGN.match(surface, char_index)
        if foreign:
            tag = "SL" if foreign[0][0].isascii() else "SH"
            if (foreign[0],tag) not in self.counts:
                yield ChartArc(ends[foreign.end()], ((foreign[0],tag),), guessed=True)
        for stop in range(char_index+1, min(len(surface), char_index+8)+1):
            word = surface[char_index:stop]
            last = word[-1]
            if not "가" <= last <= "힣":
                break
            full_end = ends[stop]
            boundaries = [(full_end,word)]
            lead,vowel,coda = self.decompose(last)
            if coda != " ":
                boundaries.append((full_end-1,word[:-1]+self.compose(lead,vowel," ")))
            for end,stem in boundaries:
                following = arcs_by_start[end] if end < len(key) else ()
                tags = {arc.analysis[0][1] for arc in following}
                # The surface may have lost ㄹ before an ending such as 느라.
                if end < len(key) and key[end] in "ㄴㅂㅅ" and tags & ENDINGS and coda == " ":
                    underlying = stem[:-1]+self.compose(lead,vowel,"ㄹ")
                    for tag in sorted(self.by_form.get(underlying, set()) & STEMS):
                        yield ChartArc(end, ((underlying,tag),), variant=True)
                if stop-char_index < 2:
                    continue
                known = self.by_form.get(stem, ())
                if end == len(key) or tags & (PARTICLES | PUNCT | {"NNG","NNP","XSN","VCP"}):
                    # Permit an unknown name before an observed noun inside a
                    # compound. Restrict bare guesses to whole initial stems.
                    if end != len(key) or start == 0:
                        for tag in ("NNG","NNP"):
                            if tag not in known:
                                yield ChartArc(end, ((stem,tag),), variant=end != full_end, guessed=True)
                if (tags & ENDINGS and upos in PREDICATIVE_UPOS
                        and not known):
                    for tag in self.guessable[upos]:
                        yield ChartArc(end, ((stem,tag),), variant=end != full_end, guessed=True)

    def transition(self, left, right):
        return self.log_transitions.get((left,right), self.backoff.get(left, -11.0))

    def chart_paths(self, surface, upos):
        parts = tuple(map(letters, surface))
        key = "".join(parts)
        if not key:
            return ()
        offsets = [0]
        for part in parts:
            offsets.append(offsets[-1]+len(part))
        original = {offset:i for i,offset in enumerate(offsets)}
        arcs = [set(self.arcs(key,start,start not in original)) for start in range(len(key))]
        guessed_functions = self.functional_guesser.arcs(surface, offsets, upos)
        functional_hosts = PREDICATE | {"EP"} if upos in PREDICATIVE_UPOS else NOMINAL_HOSTS
        chart = [{} for _ in range(len(key)+1)]
        chart[0][((),"")] = (0.0,False,False)
        for start,states in enumerate(chart[:-1]):
            if not states:
                continue
            edges = arcs[start]
            if start in original:
                edges = edges | set(self.lexical_guesses(surface,key,start,original[start],offsets,arcs,upos))
            paths = sorted(states.items(), key=lambda item:(item[1][0],item[0]), reverse=True)[:self.beam]
            for (analysis,pending),(score,variant,guessed) in paths:
                last = analysis[-1][1] if analysis else START
                choices = edges
                if last in functional_hosts and start in guessed_functions and analysis[-1] in self.counts:
                    choices = edges.union(guessed_functions[start])
                for arc in choices:
                    if pending and (arc.analysis[0][0] != pending or arc.analysis[0][1] not in {"VV","VX"}):
                        continue
                    # A standalone ending is allowed if attested. Unseen
                    # adjacencies otherwise remain possible with backoff.
                    if not analysis and arc.analysis[0][1] in ENDINGS and (START,arc.analysis[0][1]) not in self.log_transitions:
                        continue
                    value = score
                    previous = last
                    for pair in arc.analysis:
                        value += self.transition(previous,pair[1])
                        value += self.emissions.get(pair,self.guessed_emissions.get(pair[1],-6.0))
                        previous = pair[1]
                    if arc.guessed:
                        value -= 1.35
                    new = (analysis+arc.analysis,arc.next_stem)
                    old = chart[arc.end].get(new)
                    item = (value, variant or arc.variant, guessed or arc.guessed)
                    if old is None or value > old[0]:
                        chart[arc.end][new] = item
                    elif value == old[0]:
                        chart[arc.end][new] = (value, item[1] or old[1], item[2] and old[2])
        complete = []
        for (analysis,pending),(score,variant,guessed) in chart[-1].items():
            if analysis and not pending:
                score = (score+self.transition(analysis[-1][1],END))/(len(analysis)+1)
                complete.append((score,analysis,variant,guessed))
        ordered = sorted(complete, key=lambda p:(p[0]+0.28*(projected_upos(p[1])==upos),p[1]),reverse=True)
        selected = ordered[:self.beam]
        if upos != "X":
            selected.extend(p for p in ordered[self.beam:] if projected_upos(p[1]) == upos and not p[3])
        selected = selected[:self.beam+3]
        if guessed_functions:
            # Give a few verified guesses room alongside high-frequency
            # dictionary paths, without replacing the normal beam.
            selected_analyses = {path[1] for path in selected}
            novel_functions = {arc.analysis[0] for group in guessed_functions.values() for arc in group}
            reserve = [path for path in ordered[self.beam:] if path[1] not in selected_analyses
                       and not novel_functions.isdisjoint(path[1])]
            selected.extend(reserve[:3])
        return selected

    @lru_cache(maxsize=28000)
    def candidates(self, surface, upos):
        found = []
        for score,analysis,variant,guessed in self.chart_paths(surface,upos):
            readings = self._verify(surface,analysis,variant)
            if readings is not None:
                found.append(Candidate(analysis,0,score,True,readings,guessed))
        return tuple(found)

    def proposal_pools(self, surfaces):
        surfaces = tuple(map(normalize, surfaces.split() if isinstance(surfaces,str) else surfaces))
        priors = tuple(self.upos.guess_sentence(surfaces))
        pools = []
        for surface,(guess,prior) in zip(surfaces,priors):
            candidates = self.candidates(surface,guess)
            ranked = sorted(candidates,key=lambda c:(c.log_score+0.27*prior.get(projected_upos(c.analysis),-5.0),c.analysis),reverse=True)
            pools.append(tuple(ranked))
        return surfaces, priors, tuple(pools)

    def select_sentence(self, surfaces, pools):
        parsed = tuple(self._morphs(pool[0].analysis) if pool else () for pool in pools)
        decisions = []
        for i,pool in enumerate(pools):
            if not pool:
                decisions.append(Decision(pool,None,"no_candidate"))
                continue
            head = pool[0]
            eligible = tuple(c for c in pool if c.analysis[0][1] == head.analysis[0][1] and c.analysis[1:] == head.analysis[1:])
            start,end = max(0,i-2), i+3
            context,remaining,method = self._context_choice(eligible,parsed[start:end],surfaces[start:end],i-start)
            if context is not None:
                choice,reason,lexeme = context
            else:
                choice,reason = remaining[0],""
                lexeme = choice.readings[0] if len(choice.readings)==1 else ""
            decisions.append(Decision(pool,choice,method,reason,lexeme))
        return tuple(decisions)

    def analyze_sentence(self, surfaces, *, reranker=None):
        surfaces, priors, pools = self.proposal_pools(surfaces)
        if reranker is not None:
            pools = reranker.rerank(surfaces, priors, pools)
        return self.select_sentence(surfaces, pools), tuple(guess for guess,_ in priors)
