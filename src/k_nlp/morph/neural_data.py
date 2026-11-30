"""Shared native-corpus exports and character alignments for neural models."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import argparse
import json
from pathlib import Path

from .corpus import read_jsonl, write_jsonl, read_prepared, digest
from .model import save_json
from .schemes import SCHEMES, rule_analysis
from ._legacy.ksurf_jamo_analyzer import projected_upos

MAX_CHARS = 128
MAX_SLOTS = 6


def word_edits(surface, analysis):
    canonical = "".join(form for form, _ in analysis)
    markers = tuple(marker for form, tag in analysis
                    for marker in [None] * (len(form) - 1) + [tag])
    if not surface or len(markers) != len(canonical):
        raise ValueError("surface and canonical morphemes must be nonempty")
    if surface == canonical:
        return tuple((None, (tag,)) for tag in markers)
    n, m = len(surface), len(canonical)
    cost = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i, left in enumerate(surface, 1):
        for j, right in enumerate(canonical, 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (left != right))
    slots = [[] for _ in surface]
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (surface[i - 1] != canonical[j - 1]):
            slots[i - 1].append(j - 1)
            i, j = i - 1, j - 1
        elif j and cost[i][j] == cost[i][j - 1] + 1:
            slots[max(0, i - 1)].append(j - 1)
            j -= 1
        else:
            i -= 1
    result = []
    for char, positions in zip(surface, slots):
        positions.reverse()
        output = "".join(canonical[k] for k in positions)
        result.append((None if output == char else output, tuple(markers[k] for k in positions)))
    return tuple(result)


def chunk_ranges(surfaces, limit=MAX_CHARS):
    start, width = 0, 0
    for i, surface in enumerate(surfaces):
        if i > start and width + 1 + len(surface) > limit:
            yield start, i
            start, width = i, 0
        width += len(surface) + (i > start)
    if surfaces:
        yield start, len(surfaces)


def encode_form(form):
    for char, escaped in (("%", "%25"), ("+", "%2B"), (" ", "%20"),
                          ("\t", "%09"), ("\n", "%0A"), ("\r", "%0D")):
        form = form.replace(char, escaped)
    return form


def decode_form(form):
    from urllib.parse import unquote
    return unquote(form)


def canonical(analysis):
    return "+".join(encode_form(form) for form, _ in analysis)


def conllu_sentence(rows, scheme, sentence_id, *, lemma_condition=False):
    text = " ".join(row.surface for row in rows)
    lines = [f"# sent_id = {sentence_id}", "# text = " + text]
    for i, row in enumerate(rows, 1):
        if any(c in row.surface for c in "\t\n\r"):
            raise ValueError("a CoNLL-U form cannot contain tabs or line breaks")
        xpos = "+".join(tag for _, tag in row.analysis)
        upos = xpos if lemma_condition else projected_upos(rule_analysis(scheme, row.analysis))
        lines.append("\t".join((str(i), row.surface, canonical(row.analysis), upos, xpos,
                                "_", "0" if i == 1 else "1", "root" if i == 1 else "dep", "_", "_")))
    return "\n".join(lines) + "\n\n"


class ParagraphWriter:
    def __init__(self, text, labels, sentences_per_paragraph=16):
        self.text, self.labels = text, labels
        self.limit = sentences_per_paragraph
        self.parts, self.marks = [], []
        self.sentences = 0

    def add(self, rows):
        if self.parts:
            self.parts.append(" ")
            self.marks.append("0")
        for i, row in enumerate(rows):
            if i:
                self.parts.append(" ")
                self.marks.append("0")
            self.parts.append(row.surface)
            self.marks.append("0" * (len(row.surface) - 1) + ("2" if i + 1 == len(rows) else "1"))
        self.sentences += 1
        if self.sentences == self.limit:
            self.flush()

    def flush(self):
        if not self.parts:
            return
        text, marks = "".join(self.parts), "".join(self.marks)
        if len(text) != len(marks):
            raise ValueError("tokenizer labels must align to every input character")
        self.text.write(text + "\n\n")
        self.labels.write(marks + "\n\n")
        self.parts, self.marks, self.sentences = [], [], 0


def prepare_scheme(data, output, scheme):
    root = output / scheme
    root.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((data / "manifest.json").read_text())[scheme]
    counts = Counter()
    transitions = defaultdict(Counter)
    actions, tags = {None}, {None}
    maximum = 64
    summaries = {}
    for split in ("train", "dev", "test"):
        local = Counter()
        with ExitStack() as stack:
            pos = stack.enter_context((root / f"{split}.conllu").open("w", encoding="utf-8"))
            lemma = stack.enter_context((root / f"{split}.lemma.conllu").open("w", encoding="utf-8"))
            raw = stack.enter_context((root / f"{split}.txt").open("w", encoding="utf-8"))
            labels = stack.enter_context((root / f"{split}.labels").open("w", encoding="utf-8"))
            paragraphs = ParagraphWriter(raw, labels)
            def records():
                nonlocal maximum
                for sid, rows in enumerate(read_prepared(data / scheme / f"{split}.jsonl.gz"), 1):
                    local["sentences"] += 1
                    local["eojeols"] += len(rows)
                    pos.write(conllu_sentence(rows, scheme, sid))
                    lemma.write(conllu_sentence(rows, scheme, sid, lemma_condition=True))
                    paragraphs.add(rows)
                    if split == "train":
                        for row in rows:
                            counts.update(row.analysis)
                            sequence = ["<START>", *[t for _, t in row.analysis], "<END>"]
                            for left, right in zip(sequence, sequence[1:]):
                                transitions[left][right] += 1
                            maximum = max(maximum, len(canonical(row.analysis)) + 8)
                    surfaces = [row.surface for row in rows]
                    for start, end in chunk_ranges(surfaces):
                        targets = []
                        for row in rows[start:end]:
                            target = word_edits(row.surface, row.analysis)
                            if any(len(slots) > MAX_SLOTS for _, slots in target):
                                local["unrepresentable_targets"] += 1
                                target = None
                            elif split == "train":
                                for action, slots in target:
                                    actions.add(action)
                                    tags.update(slots)
                            targets.append(target)
                        local["chunks"] += 1
                        yield [surfaces[start:end], targets]
            write_jsonl(root / f"{split}.targets.jsonl.gz", records())
            paragraphs.flush()
        if local["eojeols"] != source_manifest[split]["counts"]["tokens"]:
            raise ValueError("neural export must retain the entire declared split")
        summaries[split] = dict(local)
        print(scheme, split, dict(local), flush=True)
    vocabulary = [None, *sorted(actions - {None})], [None, *sorted(tags - {None})]
    (root / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False) + "\n")
    save_json(root / "morphemes.json.gz", {
        "native_morphemes": [[f, t, n] for (f, t), n in sorted(counts.items())],
        "native_transitions": dict(transitions)})
    manifest = {"scheme": scheme, "source": source_manifest, "counts": summaries,
                "max_decode_characters": maximum, "max_edit_slots": MAX_SLOTS,
                "lemma_conditioning": "native XPOS sequence, predicted at evaluation",
                "upos_supervision": "coarse projection from native morphology; not UD gold",
                "placeholder_dependencies": True,
                "files_sha256": {p.name: digest(p) for p in root.iterdir() if p.is_file() and p.name != "manifest.json"}}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--output", type=Path, default=Path(".data/neural"))
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    args = parser.parse_args()
    for scheme in args.schemes:
        prepare_scheme(args.data, args.output, scheme)


if __name__ == "__main__":
    main()
