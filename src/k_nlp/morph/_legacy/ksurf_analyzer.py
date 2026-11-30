"""Syllable chart for K-SURF, using the frozen Sejong count model.

Construct Analyzer(model_path, ksurf_path) once to build the inverse index.
Call analyze_sentence() on whitespace-separated text or pretokenized surfaces.
Each decision retains the ranked alternatives and the reason for context choices.
Use guess_unknown=True to enable nominal guesses on unseen eojeols.
The chart is the default. Whole-eojeol lookup is an opt-in benchmark setting.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

from .ksurf_local_context import LocalContext
from .ksurf_unknown import NominalGuesser


START, END = "<START>", "<END>"
STEMS = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN", "EP"}
ENDINGS = {"EP", "EF", "EC", "ETM", "ETN"}
NOUNS = {"NNG", "NNP", "NR", "XR"}
SYMBOL_FORMS = {"*SLASH*": "/", "*LRB*": "(", "*RRB*": ")"}
JAMO_ENDINGS = set("ㄴㄹㅁㅂㅅㅆ")
VOWEL_HEADS = set("ㅏㅓㅕㅡㅣㅜ")
NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")
BOUNDARY_ENDINGS = {"는", "니", "냐", "네", "나", "시", "오"}
LEXICAL_WINDOW = 2


@dataclass(frozen=True)
class Edge:
    analysis: tuple
    variant: bool = False
    next_stem: str = ""


class PrefixIndex:
    def __init__(self):
        self.entries = defaultdict(set)
        self.lengths = defaultdict(set)

    def add(self, text, entry):
        if text:
            self.entries[text].add(entry)
            self.lengths[text[0]].add(len(text))

    def matches(self, text, start):
        for width in self.lengths.get(text[start], ()):
            end = start + width
            if end <= len(text):
                for entry in self.entries.get(text[start:end], ()):
                    yield end, entry


@dataclass(frozen=True)
class Candidate:
    analysis: tuple
    count: int
    log_score: float
    chart_verified: bool
    readings: tuple = ()
    guessed: bool = False


@dataclass(frozen=True)
class Decision:
    candidates: tuple
    choice: Candidate | None
    method: str
    explanation: str = ""
    lexeme: str = ""
    local_choice: Candidate | None = None


class Analyzer:
    def __init__(self, model_path, ksurf_path, beam=24, context_model=None, guess_unknown=False, use_lookup=False):
        if beam < 1:
            raise ValueError("beam must be positive")
        sys.path.insert(0, str(Path(ksurf_path).resolve()))
        from ksurf import disambiguate, engine, lexicon, variants
        from ksurf.context import Context, ARGUMENT_WINDOW, _arguments
        from ksurf.rules.jamo import decompose
        from ksurf.types import Morpheme

        self.engine, self.lexicon, self.variants = engine, lexicon, variants
        self.disambiguate, self.Context, self.arguments = disambiguate, Context, _arguments
        self.argument_window, self.morpheme = ARGUMENT_WINDOW, Morpheme
        self.decompose = decompose
        self.local_context = None
        if context_model is not None:
            import hashlib

            self.local_context = LocalContext.load(context_model)
            model_hash = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
            if self.local_context.summary["source_model_sha256"] != model_hash:
                raise ValueError("context model was trained against a different Sejong count model")
        self.beam = beam
        with gzip.open(model_path, "rt", encoding="utf-8") as stream:
            saved = json.load(stream)
        self.training = saved["summary"]
        model = saved["model"]
        self.use_lookup = use_lookup
        self.lookup = {
            surface: {tuple(map(tuple, row["analysis"])): row["count"] for row in entries}
            for surface, entries in model["surface_analyses"].items()
        } if use_lookup else {}
        # Retain only spellings for seen/unseen evaluation when lookup is off.
        self.observed_surfaces = self.lookup.keys() if use_lookup else frozenset(model["surface_analyses"])
        self.counts = {(form, tag): count for form, tag, count in model["morpheme_counts"]}
        self.transitions = model["within_eojeol_pos_transitions"]
        totals = Counter()
        for (_, tag), count in self.counts.items():
            totals[tag] += count
        self.emissions = {pair: 0.5 * math.log(count / totals[pair[1]]) for pair, count in self.counts.items()}
        self.log_transitions = {
            (left, right): math.log(count / sum(targets.values()))
            for left, targets in self.transitions.items() for right, count in targets.items()
        }
        self.direct, self.inverse, self.templates = PrefixIndex(), PrefixIndex(), PrefixIndex()
        self.tails = defaultdict(PrefixIndex)
        self.empty_tails = defaultdict(set)
        self.by_form = defaultdict(set)
        for form, tag in self.counts:
            if form in engine.CONTROL_MORPHS:
                continue
            self.by_form[form].add(tag)
            self.direct.add(SYMBOL_FORMS.get(form, form), Edge(((form, tag),)))
        self._compile_boundaries(decompose)
        self._compile_lexical()
        self.guesser = NominalGuesser(self) if guess_unknown else None

    def _morphs(self, analysis):
        return tuple(self.morpheme(form, pos) for form, pos in analysis)

    def _anchors(self, analysis, morphs):
        entries = self.lexicon.readings_for(*analysis[0])
        if entries:
            classes = {row["realization_class"] for row in entries}
            for cls in sorted(classes & self.engine.SUPPORTED_REALIZATION_CLASSES):
                yield self.engine.realize_as(morphs, cls), tuple(row["lexeme"] for row in entries if row["realization_class"] == cls)
        else:
            yield self.engine.realize(morphs), ()

    def _compile_boundaries(self, decompose):
        heads = set()
        for form, tag in self.counts:
            if tag not in ENDINGS or form in self.engine.CONTROL_MORPHS:
                continue
            head = form[0]
            lead, vowel, _ = decompose(head)
            if head not in JAMO_ENDINGS | BOUNDARY_ENDINGS and not (lead == "ㅇ" and vowel in VOWEL_HEADS):
                continue
            key = (head, tag)
            heads.add(key)
            if len(form) == 1:
                self.empty_tails[key].add((form, tag))
            else:
                self.tails[key].add(form[1:], (form, tag))

        # Factor the unchanged ending suffix out of each local rewrite. At
        # search time the suffix index recovers the full tagged ending.
        for stem in self.counts:
            if stem[1] not in STEMS or not stem[0] or not ('가' <= stem[0][-1] <= '힣'):
                continue
            for head in sorted(heads):
                if (stem[1], head[1]) not in self.log_transitions:
                    continue
                pair = (stem, head)
                if not self._licensed_coda(pair):
                    continue
                for surface, _ in self._anchors(pair, self._morphs(pair)):
                    if surface != stem[0] + head[0]:
                        self.templates.add(surface, (stem, head))

    def _add_inverse(self, analysis, include_variants=False):
        morphs = self._morphs(analysis)
        literal = "".join(form for form, _ in analysis)
        for anchor, _ in self._anchors(analysis, morphs):
            if not anchor:
                continue
            if anchor != literal:
                self.inverse.add(anchor, Edge(analysis))
            if include_variants:
                surfaces = self.variants.expand({anchor}, morphs) | self.variants.bonmal_pair(morphs)
                for surface in surfaces - {anchor, literal}:
                    self.inverse.add(surface, Edge(analysis, variant=True))

    def _compile_lexical(self):
        endings = [pair for pair in self.counts if pair[1] in ENDINGS]
        particles = [pair for pair in self.counts if pair[1].startswith("J")]
        # Complete endings are needed for rules whose guard looks beyond the
        # first syllable, including honorific and copular contractions.
        for form in ("하", "되", "시", "이", "말", "지"):
            for tag in STEMS.intersection(self.by_form.get(form, ())):
                for ending in endings:
                    if (tag, ending[1]) in self.log_transitions:
                        self._add_inverse(((form, tag), ending), include_variants=True)
        for form in ("나", "저", "너", "누구", "무엇", "뭐", "것", "거", "이것", "그것", "저것", "터", "데"):
            for tag in self.by_form.get(form, ()):
                for particle in particles:
                    if (tag, particle[1]) in self.log_transitions:
                        self._add_inverse(((form, tag), particle), include_variants=True)
                if "VCP" in self.by_form.get("이", ()) and (tag, "VCP") in self.log_transitions:
                    for ending in endings:
                        if ("VCP", ending[1]) in self.log_transitions and ending[0].startswith(
                            ("ㄴ", "었", "에요", "니", "지", "다", "라", "야")
                        ):
                            self._add_inverse(((form, tag), ("이", "VCP"), ending), include_variants=True)

        # Productive /로/ allomorph. Whole-path replay checks the host coda.
        if ("로", "JKB") in self.counts:
            self.inverse.add("으로", Edge((("로", "JKB"),)))
        for (stem, link, following), spellings in self.lexicon.compound_predicates().items():
            if (link, "EC") not in self.counts or not {"VV", "VX"}.intersection(self.by_form.get(following, ())):
                continue
            for tag in {"VV", "VA"}.intersection(self.by_form.get(stem, ())):
                for spelling, _ in spellings:
                    self.inverse.add(spelling, Edge(((stem, tag), (link, "EC")), variant=True, next_stem=following))
        for base, spelling in self.lexicon.sait_siot().items():
            for split in range(1, len(base)):
                left, right = base[:split], base[split:]
                for left_tag in NOUNS.intersection(self.by_form.get(left, ())):
                    for right_tag in NOUNS.intersection(self.by_form.get(right, ())):
                        self.inverse.add(spelling, Edge(((left, left_tag), (right, right_tag)), variant=True))

    def _edges(self, surface, start):
        yield from self.direct.matches(surface, start)
        yield from self.inverse.matches(surface, start)
        for end, (stem, head) in self.templates.matches(surface, start):
            for ending in self.empty_tails.get(head, ()):
                yield end, Edge((stem, ending))
            if end < len(surface) and head in self.tails:
                for final, ending in self.tails[head].matches(surface, end):
                    yield final, Edge((stem, ending))
        number = NUMBER.match(surface, start)
        if number and (number[0], "SN") not in self.counts:
            yield number.end(), Edge(((number[0], "SN"),))

    def _chart_paths(self, surface):
        # A state is (tagged morphemes, required next compound stem). Each
        # edge consumes a nonempty surface span, even when it emits several
        # morphemes or restores a morpheme with no independent spelling.
        chart = [dict() for _ in range(len(surface) + 1)]
        chart[0][((), "")] = (0.0, False)
        for start in range(len(surface)):
            if not chart[start]:
                continue
            edges = set(self._edges(surface, start))
            paths = sorted(chart[start].items(), key=lambda item: (item[1][0], item[0]), reverse=True)[:self.beam]
            for (analysis, pending), (score, used_variant) in paths:
                last = analysis[-1][1] if analysis else START
                for end, edge in edges:
                    if pending and (edge.analysis[0][0] != pending or edge.analysis[0][1] not in {"VV", "VX"}):
                        continue
                    value = score
                    prev = last
                    for pair in edge.analysis:
                        transition = self.log_transitions.get((prev, pair[1]))
                        if transition is None:
                            break
                        value += transition + self.emissions.get(pair, -5.0)
                        prev = pair[1]
                    else:
                        key = (analysis + edge.analysis, edge.next_stem)
                        old = chart[end].get(key)
                        chart[end][key] = (value, edge.variant or used_variant or (old[1] if old else False))
        complete = []
        for (analysis, pending), (score, variant) in chart[-1].items():
            if not analysis or pending:
                continue
            ending = self.log_transitions.get((analysis[-1][1], END))
            if ending is not None:
                complete.append(((score + ending) / (len(analysis) + 1), analysis, variant))
        return sorted(complete, reverse=True)[:self.beam]

    def _licensed_coda(self, analysis):
        # Bare ㅅ can attach to an open syllable or follow licensed ㄹ drop.
        # The generic forward jamo merger would also overwrite ㄷ in 걷+ㅅ.
        return all(
            self.decompose(left[-1])[2] in {"", " ", "ㄹ"}
            for (left, left_tag), (right, right_tag) in zip(analysis, analysis[1:])
            if left and left_tag in STEMS and right.startswith("ㅅ") and right_tag in ENDINGS
        )

    def _verify(self, surface, analysis, variant):
        if not self._licensed_coda(analysis):
            return None
        morphs = self._morphs(analysis)
        # K-SURF's engine works on ordinary punctuation. Translate Sejong's
        # annotation placeholders for replay and preserve its output tags.
        if any(m.form in SYMBOL_FORMS for m in morphs):
            morphs = tuple(self.morpheme(SYMBOL_FORMS.get(m.form, m.form), m.pos) for m in morphs)
        try:
            anchors = tuple(self._anchors(analysis, morphs))
            exact = [(anchor, readings) for anchor, readings in anchors if anchor == surface]
            if exact:
                return tuple(sorted({r for _, readings in exact for r in readings}))
            literal = "".join(m.form for m in morphs)
            if variant or literal == surface:
                matching = [readings for anchor, readings in anchors if anchor and surface in (
                    self.variants.expand({anchor}, morphs) | self.variants.bonmal_pair(morphs)
                )]
                if matching:
                    return tuple(sorted({r for readings in matching for r in readings}))
        except (IndexError, ValueError):
            # Some corpus tag sequences are outside the forward engine's domain.
            return None
        return None

    @lru_cache(maxsize=65536)
    def candidates(self, surface):
        """Merge forward-verified chart analyses with dev-attested entries."""
        surface = unicodedata.normalize("NFC", surface)
        prior = self.lookup.get(surface, {})
        found = {}
        for score, analysis, variant in self._chart_paths(surface) if surface else ():
            readings = self._verify(surface, analysis, variant)
            if readings is not None:
                found[analysis] = Candidate(analysis, prior.get(analysis, 0), score, True, readings)
        for analysis, count in prior.items():
            if analysis not in found and self._licensed_coda(analysis):
                found[analysis] = Candidate(analysis, count, 0.0, False)
        if self.guesser is not None and not prior:
            for analysis, score in self.guesser.propose(surface, tuple(found.values())):
                if analysis in found:
                    continue
                readings = self._verify(surface, analysis, False)
                if readings is not None:
                    found[analysis] = Candidate(analysis, 0, score, True, readings, guessed=True)
        # For observed spellings use the frozen empirical preference. For
        # novel analyses use the chart score estimated from the dev counts.
        return tuple(sorted(found.values(), key=lambda c: (c.count, c.log_score if not c.count else 0.0, c.analysis), reverse=True))

    def _context_choice(self, candidates, parsed, surfaces, index):
        positive, contradicted = [], set()
        for candidate in candidates:
            readings = self.lexicon.readings_for(*candidate.analysis[0])
            if len(readings) < 2:
                continue
            target = self._morphs(candidate.analysis)
            sentence = parsed[:index] + (target,) + parsed[index + 1:]
            arguments = self.arguments(sentence, index, self.argument_window)
            context = self.Context(sentence, index, surfaces, arguments)
            _, _, chosen, explanation = self.disambiguate.analyze(target, arguments, context)
            if chosen is not None:
                if chosen.surface == surfaces[index] or set(chosen.lexeme.split("/")).intersection(candidate.readings):
                    positive.append((candidate, explanation, chosen.lexeme))
                else:
                    contradicted.add(candidate)
        if len(positive) == 1:
            return positive[0], candidates, "context"
        if positive:
            # Candidates arrive in probability order. When context identifies
            # the stem but leaves competing POS sequences, rank that subset.
            return positive[0], candidates, "context+probability"
        remaining = tuple(candidate for candidate in candidates if candidate not in contradicted) or candidates
        if len(remaining) == 1 and contradicted:
            return (remaining[0], "K-SURF context excludes the competing lexical readings", ""), remaining, "context"
        return None, remaining, "context+probability" if len(remaining) < len(candidates) else "probability"

    def analyze_sentence(self, surfaces, *, include_guesses=True):
        """Analyze one sentence, using provisional neighbours for context."""
        if isinstance(surfaces, str):
            surfaces = surfaces.split()
        surfaces = tuple(unicodedata.normalize("NFC", word) for word in surfaces)
        pools = [self.candidates(word) for word in surfaces]
        if not include_guesses and self.guesser is not None:
            pools = [tuple(candidate for candidate in pool if not candidate.guessed) for pool in pools]
        provisional = tuple(pool[0].analysis if pool else () for pool in pools)
        parsed = tuple(self._morphs(analysis) for analysis in provisional)
        decisions = []
        for index, pool in enumerate(pools):
            if not pool:
                decisions.append(Decision(pool, None, "no_candidate"))
                continue
            ranked = pool
            eligible = pool
            context_index, context_parsed, context_surfaces = index, parsed, surfaces
            if self.local_context is not None:
                ranked = self.local_context.rerank(pool, surfaces, provisional, index)
                head = ranked[0].analysis
                # Lexical sense rules can choose a stem with the same POS
                # and ending analysis. The learned model owns POS and shape.
                eligible = tuple(candidate for candidate in ranked
                                 if candidate.analysis[0][1] == head[0][1] and candidate.analysis[1:] == head[1:])
                start, end = max(0, index - LEXICAL_WINDOW), index + LEXICAL_WINDOW + 1
                context_index = index - start
                context_parsed, context_surfaces = parsed[start:end], surfaces[start:end]
            context, remaining, method = self._context_choice(eligible, context_parsed, context_surfaces, context_index)
            if context is not None:
                choice, explanation, lexeme = context
                decisions.append(Decision(pool, choice, method, explanation, lexeme, ranked[0]))
            else:
                choice = remaining[0]
                lexeme = choice.readings[0] if len(choice.readings) == 1 else ""
                if self.local_context is not None and choice != pool[0] and method == "probability":
                    method = "local_context"
                decisions.append(Decision(pool, choice, method if len(pool) > 1 else "unique",
                                          lexeme=lexeme, local_choice=ranked[0]))
        return tuple(decisions)
