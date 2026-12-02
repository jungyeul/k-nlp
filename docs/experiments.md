> Historical experiment and reproduction notes. The public release interface is documented in the root README. UPOS experiments are retained here as prior work and are outside the current public morphology API.

# K-NLP

**K-Morph = K-POS + K-Surf**

Korean morphological analysis and generation

K-NLP is the top-level library. K-Morph provides sentence analysis with
Sejong, KAIST, or Penn Korean morpheme-level POS tags, surface generation,
and independent word-level UPOS tagging.

## Install

```sh
python -m pip install -e .
```

## Select an analysis scheme

```python
from k_nlp import KMorph

kaist = KMorph("kaist", models="models")
for word in kaist.analyze("그는 학교에 갔다."):
    print(word.surface, word.morphemes)

penn = KMorph("penn", models="models")
for word in penn.analyze("그는 학교에 갔다."):
    print(word.surface, word.morphemes)

upos = KMorph("upos-kaist", models="models")
for word in upos.analyze(["그는", "학교에", "갔다", "."]):
    print(word.surface, word.upos)
```

| Scheme | Prediction unit | Returned labels |
|---|---|---|
| `sejong` | Eojeol | Canonical morphemes and Sejong XPOS |
| `kaist` | Eojeol | Canonical morphemes and KAIST XPOS |
| `penn` | Eojeol | Canonical morphemes and Penn Korean XPOS |
| `upos-kaist` | UD token | UPOS trained on UD Korean KAIST |
| `upos-gsd` | UD token | UPOS trained on UD Korean GSD |

Morphological analysis retains attached punctuation inside the eojeol.
KAIST eojeols are reconstructed using CoNLL-U `SpaceAfter=No`. Penn
eojeols are reconstructed using the source header's `~` attachment
notation. UPOS evaluation uses the original UD word/token boundaries.
Supplying a token list to an UPOS model preserves those boundaries.
For raw strings the UPOS interface uses a simple punctuation tokenizer.
Use `models="/path/to/models"` or the `K_NLP_MODELS` environment variable
when loading models from outside the project directory.

The morphological analyzers share the Sejong jamo chart, inverse
realization rules, productive guesses, and context features at ±2 eojeols.
A native-tag adapter supplies realization categories and preserves the
source morpheme sequence and native output tags. A learned morpheme/tag
distribution and native transition model propose native tag alternatives.
The linear reranker learns from training candidates and is calibrated
on development data. The UPOS modes train independent spelling/context
models directly on the UD UPOS labels.

## Generate surface forms

```python
from k_nlp import KMorph

KMorph("sejong").generate("나서/VV+었/EP+다/EF").surface
# 나섰다

KMorph("kaist").generate("나서/pvg+었/ep+다/ef").surface
# 나섰다

KMorph("penn").generate("나서/VV+었/EPF+다/EFN").surface
# 나섰다

KMorph("penn").generate("그/NPN+은/PAU").surface
# 그는

KMorph("sejong", models="models").generate("나서+었+다").surface
# 나섰다
```

Tagged generation uses the included K-Surf engine. Untagged generation
uses the selected model's morpheme inventory, native tag transitions,
and lexical-category guesses to infer tag sequences. The result also
returns alternative spellings and the considered analyses. Contextual
argument heads can be supplied with `arguments=[...]` for lexical
ambiguities handled by K-Surf.

```sh
k-morph --scheme penn --models models "그는 학교에 갔다."
k-morph --scheme kaist --generate "나서/pvg+었/ep+다/ef"
```

## Prepare the data

The declared UPOS sources are UD v2.9 Korean KAIST and GSD, with their
published train/dev/test splits. The KAIST morphology model also learns
from the native morpheme strings and XPOS sequences in that KAIST release.

The Penn split is applied to document IDs before their extensions.

* All two-digit `dd.k.fid.utf8` documents go into extra training once.
* Six-digit IDs ending in `0` go into test.
* Six-digit IDs ending in `9` go into development.
* Other six-digit IDs go into training.

The supplied extra-training directory is labeled `Ver1.1`. Its 33 files
are byte-identical to the two-digit files in the combined Penn directory.
The resulting split contains 118 training files, 9 development files,
and 18 test files.

```sh
python scripts/prepare.py \
  --penn "$PENN_V2_UTF8" \
  --extra "$PENN_OLDER_UTF8" \
  --kaist "$UD_V29_KAIST" \
  --gsd "$UD_V29_GSD" \
  --output .data
```

Source file checksums, record counts, and the Penn split policy are saved
in `.data/manifest.json`. Training uses canonical morphemes and tags,
including corpus-specific allomorphs.

## Train and evaluate

```sh
python -m k_nlp.morph.train --scheme kaist --data .data --models models
python -m k_nlp.morph.train --scheme penn --data .data --models models
python -m k_nlp.morph.train --scheme upos-kaist --data .data --models models
python -m k_nlp.morph.train --scheme upos-gsd --data .data --models models

python -m k_nlp.morph.evaluate --scheme kaist \
  --data .data --models models --output results/kaist-test.json
python -m k_nlp.morph.evaluate --scheme penn \
  --data .data --models models --output results/penn-test.json
python -m k_nlp.morph.evaluate --scheme upos-kaist \
  --data .data --models models --output results/upos-kaist-test.json
python -m k_nlp.morph.evaluate --scheme upos-gsd \
  --data .data --models models --output results/upos-gsd-test.json
```

Morphology training uses beam 36, a shortlist of 12, and a deterministic
one-in-eight sentence sample to fit the pairwise context ranker. The
development objective is the mean of segmentation F1 and exact eojeol
XPOS accuracy. Word-level UPOS models tune their context score scale
on their own development split. The neural experiments use Python 3.12.3,
PyTorch 2.2.0, Transformers 4.46.2, and Stanza 1.11.1.

To include the cleaned Sejong XML during data preparation, add
`--sejong "$CLEANED_SEJONG"` to the preparation command. Rebuild the
existing full-data Sejong symbolic training pipeline using:

```sh
python scripts/train_sejong.py \
  --dataset "$CLEANED_SEJONG" --models models
python -m k_nlp.morph.evaluate --scheme sejong \
  --data .data --models models --jobs 4 --output results/sejong-test.json
```

## Evaluation measures

The primary morphological accuracy measure is exact full analysis: an
eojeol is correct only when its entire ordered morpheme/tag sequence
matches the reference. Segmentation F1 uses the longest common subsequence
of canonical morpheme forms, micro-averaged over the test set. Candidate coverage is measured on the returned
shortlist. Generation is measured from both gold and predicted analyses,
with preferred-form accuracy, variant-tolerant accuracy, and returned-set
coverage. Variant-tolerant accuracy accepts ordinary spelling alternatives
of the selected lexical reading, such as 되었다/됐다. A different or
unresolved lexical reading remains incorrect. Returned-set coverage also
counts the retained competing readings, so it is a separate diagnostic.

The current rules + context models give these results on their own test sets.

| Morphology scheme | Test eojeols | Segmentation F1 | Exact full analysis |
|---|---:|---:|---:|
| Sejong | 433,707 | 95.69% | 89.21% |
| KAIST | 25,257 | 93.09% | 79.25% |
| Penn | 15,197 | 93.26% | 87.25% |

| UPOS model | Test UD tokens | Accuracy |
|---|---:|---:|
| UD KAIST v2.9 | 28,366 | 84.70% |
| UD GSD v2.9 | 11,677 | 83.64% |

| Morphology scheme | Gold-input generation | Gold-input coverage | Analysis round-trip generation | Round-trip coverage |
|---|---:|---:|---:|---:|
| Sejong | 97.98% | 99.76% | 98.46% | 99.99% |
| KAIST | 96.63% | 99.70% | 97.14% | 99.91% |
| Penn | 96.58% | 97.19% | 99.68% | 99.87% |

Candidate verification uses the observed input spelling, so an alternative
analysis can reproduce that spelling while differing from the reference.
Gold-input generation measures realization directly from the annotated
morphemes and tags.

UPOS reports measure token accuracy separately on the KAIST and GSD test
sets with their original token boundaries. Every model uses its declared
test split. Results are stored in `results/`.

Prepared corpora and trained weights are stored under the ignored `.data/`
and `models/` directories. The five symbolic model folders together occupy
about 25 MB in compressed form. The included K-Surf source and lexical
resources are reused by every morphology inventory.

## Neural analysis backends

Two optional neural approaches share the K-Surf generator:

* `backend="kanana"`: the native symbolic chart and context model propose
  analyses, and a trained Kanana adapter reranks the frozen shortlist.
  Released adapters cover Sejong, KAIST, and Penn.
* `backend="stanza"`: a trained sentence/word tokenizer, native POS tagger,
  and canonical morpheme decoder. Experiments cover Sejong, Penn, and KAIST.

```sh
python -m pip install -e '.[kanana,stanza]'
```

```python
from k_nlp import KMorph

hybrid = KMorph("penn", backend="kanana", models="models")
stanza_model = KMorph("kaist", backend="stanza", models="models")

# Lists preserve supplied sentence/eojeol boundaries.
analyses = stanza_model.analyze(["그는", "학교에", "갔다."])
# Raw text uses Stanza's trained sentence and word boundary models.
sentences = stanza_model.analyze_sentences("그는 학교에 갔다. 나는 집에 왔다.")

# Every backend uses the same native-tag adapters and K-Surf engine.
# Generation alone does not load a neural backbone.
form = stanza_model.generate("나서/pvg+었/ep+다/ef").surface
```

The Kanana model is `kakaocorp/kanana-nano-2.1b-base`, revision
`3d1ace1214dbebf52b9d2cd6f18b78857194d72b`. Training uses LoRA and
bidirectional character edit/tag heads, as in the earlier Sejong experiment.
For Penn and KAIST, three full epochs use only the respective training
split. The adapter epoch and the symbolic/edit/tag score weights are
selected on development exact full-analysis accuracy, with segmentation
F1 breaking ties. The shortlist
is held fixed, and its symbolic first choice reproduces the baseline.
The released Sejong model is the earlier full-training three-epoch
checkpoint (seed 31), with its original development-selected edit/tag
weights of 2 and 4 and symbolic context scale 0.5. Its legacy symbolic
shortlist and score convention are retained during reranking. The newer
Penn and KAIST experiments use seed 1111. Neural UPOS runs are deferred.

The Stanza version is pinned to 1.11.1. Its POS tagger combines learned
word embeddings, static Korean CoNLL-2017 vectors, independently trained
forward/backward character language models, and fully fine-tuned
`klue/bert-base` embeddings, with a learned mixture of all 12 encoder layers. In stock Stanza the character language models
replace the ordinary character encoder. The sentence/word tokenizer uses
Stanza's recurrent model; it does not use BERT. It follows Stanza's sampled
character-span schedule. POS and canonical-decoder training use three
complete passes, with seed 1111. POS batches use at most 32 sentences and
256 eojeols, except a longer individual sentence is retained on its own.

Canonical forms are represented in the lemma column and their native tags
in the XPOS column. The canonical decoder uses the native XPOS sequence as
its conditioning input, supplied through Stanza's POS-conditioning slot.
Training uses reference tags and evaluation uses predicted tags. This is
an internal conditioning field, separate from word-level UD UPOS. The
native tagger's coarse UPOS labels are projected from the native analyses.
Whole-eojeol lemma dictionary ensembling is disabled, and the unused
dictionaries are removed from the released decoder checkpoint. Literal `+`, percent
signs, and whitespace within canonical morphemes are escaped reversibly.

```sh
python -m k_nlp.morph.neural_data --schemes penn kaist sejong
python -m k_nlp.morph.train_kanana export --scheme penn
python -m k_nlp.morph.train_kanana export --scheme kaist
python -c 'from huggingface_hub import snapshot_download; snapshot_download("kakaocorp/kanana-nano-2.1b-base", revision="3d1ace1214dbebf52b9d2cd6f18b78857194d72b")'
python -m k_nlp.morph.train_kanana train --scheme penn
python -m k_nlp.morph.train_kanana train --scheme kaist

# Download static Korean word vectors once.
python -c 'import stanza; stanza.download("ko", processors={"pretrain":"conll17"}, model_dir="models/stanza/resources")'
python -m k_nlp.morph.train_stanza --scheme penn
python -m k_nlp.morph.train_stanza --scheme kaist
python -m k_nlp.morph.train_stanza --scheme sejong --bert-attention eager

# Substitute each trained scheme and backend as appropriate.
python -m k_nlp.morph.evaluate_neural predict --scheme penn --backend stanza
python -m k_nlp.morph.evaluate_neural score --scheme penn --backend stanza
python -m k_nlp.morph.evaluate_neural score --scheme penn --backend kanana
python -m k_nlp.morph.evaluate_tokenization --scheme penn \
  --output results/penn-stanza-raw-test.json
python -m k_nlp.morph.compare_results
```

The Sejong rerun selects standard BERT attention with `--bert-attention eager`.
With PyTorch 2.2.0 and Transformers 4.46.2, the optimized SDPA path produced
non-finite gradients on a long mixed-length training batch. Replaying its
inputs and saved BERT weights reproduced the failure; eager attention gave
finite gradients. This changes the attention implementation, retaining the
BERT architecture, all training examples, and the three-epoch settings.
The implementation is recorded in model metadata and reused for inference.
Older checkpoints without this field retain their original loading behavior.

First-best comparisons retain the reference sentence/eojeol boundaries
for every system. Raw-text tokenization, sentence boundaries, and complete
analysis are scored separately for Stanza, using original source-file
groups with sentences joined by spaces and no supplied sentence boundaries. No test predictions determine
training checkpoints or calibration weights. Neural checkpoints are saved
under the ignored `models/kanana/` and `models/stanza/` directories.
Neural backends require separate pretrained backbone downloads. Set
`K_NLP_OFFLINE=1` to require cached Kanana files. Reported neural results
are added after complete held-out evaluation. `results/native-comparison.md`
and `.json` collect completed first-best scores and development-based
backend recommendations; incomplete comparisons remain marked pending.

Stanza code is Apache-2.0 licensed. KLUE BERT weights are CC BY-SA 4.0.
Resource and corpus licenses remain applicable to checkpoint distribution.

## Validate

```sh
python -m unittest discover -s tests -v
```

The suite includes the existing K-Surf realization tests and native-tag
checks for KAIST, Penn, canonical allomorphs, and punctuation attachment.

## Native canonical forms and realization

The native analyses remain unchanged. Allomorph selection happens only in
input supplied to K-Surf, so the returned Penn or KAIST morphemes still
match their corpus's canonical representation.

Penn generation selects `은/는`, `을/를`, `이/가`, `과/와`, and `으로/로`
from the realized host, including when a particle follows an inflected
ending. Past `았/었` additionally depends on stem vowels, ㅡ deletion,
ㅂ-irregular class membership, and preceding prefinal endings. It is not
selected solely by whether the preceding syllable ends in a consonant.
For example, `않/VX+었/EPF+다/EFN` yields `않았다`, and
`대하/VV+어서/ECS+은/PAU` yields `대해서는`.

Bound KAIST endings preserve existing codas: `좋/paa+ㄴ/etm` yields
`좋은`, `넣/pvg+ㅁ/etn` yields `넣음`, and
`끝나/pvg+ㅆ/ep+ㄹ/etm` yields `끝났을`. Verbal past/adjectival `ㄴ`
and verbal present `는` remain distinct. The existential descriptive
stems `있` and `없` take the present adnominal `는` when supplied with
the representative bound ending. Explicit Sejong allomorphs are retained.

These implementation notes record observed corpus representations and
linguistic rules for the eventual paper revision. Check the original
Penn and KAIST annotation guidelines before describing their conventions
as universal across a treebank. Pronunciation of non-Hangul hosts and
particle attachment across punctuation/parentheses still require care;
the current adapter preserves existing behavior or the supplied form
in those cases. No manuscript or corpus annotation was changed here.

Audit gold-input realization independently of analysis or neural ranking:

```sh
PYTHONPATH=src python scripts/audit_realization.py \
  --schemes sejong kaist penn --split test \
  --output output/realization-audit
```

The audit distinguishes the preferred spelling, ordinary spelling
alternatives, competing lexical readings, and uncovered forms. Detailed
corpus examples stay under ignored `output/`, with original identifiers,
context, input analyses, generated forms, and source hashes. The existing
experiment reports remain the frozen results of their original rule
version; these restoration audits are separate measurements.

## Arguments and lexical selection during generation

Generation checks the ambiguous-predicate inventory before applying an
inflection class. Sentence generation extracts case-marked argument heads,
quotative/interrogative content, and lexical continuations from the available
clause. This scope is independent of the ±2 context used by the POS ranker.
Temporal heads such as 때 after an adnominal predicate are not treated as
that predicate's selected arguments. Productive auxiliaries such as 주다
do not by themselves select the meaning of 묻다.

```python
from k_nlp import KMorph

morph = KMorph("sejong", models="models")
forms = morph.generate_sentence([
    "선생님/NNG+께/JKB",
    "나이/NNG+를/JKO",
    "묻/VV+었/EP+다/EF",
])
print(" ".join(form.surface or "?" for form in forms))
print(forms[-1].lexeme, forms[-1].realization_class)
print(forms[-1].explanation)

# A single target can instead receive explicit argument heads and cases.
form = morph.generate("묻/VV+었/EP+다/EF", arguments=[("나이", "ACC")])
```

`generate_sentence` accepts tagged strings, native form/tag sequences, or
`TokenAnalysis` objects. Observed spellings in `TokenAnalysis` are ignored
when generating. `Generation.spelling_alternatives` contains variants of the
selected reading; `Generation.lexical_readings` retains competing lexical
entries separately. The older `alternatives` field continues to expose the
combined returned set for compatibility.

Dictionary frames and explicit lexical evidence are applied first. A small
corpus model supplies case-conditioned argument preferences, followed by
context probabilities when rule evidence is insufficient. Its features are
argument heads/cases, existing semantic judgments about those heads, and
nearby canonical morphemes. No target surface spelling is used at inference.
These are count-based resources, with no neural backbone required:

```sh
PYTHONPATH=src python -m k_nlp.morph.train_lexical \
  --schemes sejong kaist penn --data .data --models models
PYTHONPATH=src python scripts/audit_realization.py \
  --context-policy arguments --output output/realization-arguments
```

Training labels come only from training eojeols whose spellings identify a
unique realization class under the existing grammar. Class-neutral or
unmatched forms are skipped. The respective development split selects the
probability weights. Test data do not populate the argument tables or tune
weights. Models are stored under ignored `models/realization/` and are loaded
lazily by K-Morph. The `legacy` audit policy reproduces the earlier ±2
realization context; frozen experiment reports are not overwritten.
