# K-NLP

**K-Morph = K-POS + K-Surf**

Source repository: [https://github.com/jungyeul/k-nlp](https://github.com/jungyeul/k-nlp).

K-Morph combines **K-POS** for Korean morphological analysis and POS tagging
with **K-Surf** for surface generation. Both support the native **Sejong**,
**KAIST**, and **Penn Korean** annotation schemes through a common Python
interface within the K-NLP library. To our knowledge, K-Morph is the first
Python library to integrate analysis and generation for all three native
representations.

These schemes differ in morpheme boundaries, grammatical categories, and
canonical forms. Selecting a scheme preserves those conventions for both
analysis and generation, making the output compatible with the chosen
corpus representation. This matters for lexical search, corpus annotation,
grammatical editing, and downstream language processing.

- **K-POS:** sentence → canonical morphemes and POS labels.
- **K-Surf:** canonical morphemes and POS labels → written sentence.

The Python hierarchy follows this organization:

```text
k_nlp
└── kmorph
    ├── kpos   # Morphological analysis and POS tagging
    └── ksurf  # Surface generation
```

```python
from k_nlp.kmorph import kpos, ksurf
```

## Installation

Use Python 3.10 or later. The PyPI distribution is named `korean_nlp`;
Python imports continue to use `k_nlp`. Install from PyPI:

```sh
python3 -m pip install korean_nlp
```

### Install from a GitHub download or local checkout

From the directory containing `pyproject.toml`, create an environment and
install the source directly:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
```

This builds the package automatically. The activation command above is for
macOS/Linux; on Windows use `.venv\Scripts\activate`.

### Install the included release wheel

The repository also includes the prebuilt wheel and source archive in
`dist/`. From the repository root, install the wheel with:

```sh
python3 -m pip install dist/korean_nlp-0.1.1-py3-none-any.whl
```

To rebuild those release files from the source:

```sh
python3 -m pip install build
python3 -m build
```

See the [release guide](https://github.com/jungyeul/k-nlp/blob/main/docs/releasing.md)
for package checks and publishing instructions.

The pip package contains the Python library, linguistic rules, and lexical
resources. Trained models are obtained separately through the library's
download function.

### Download models once

After installation, run:

```python
import k_nlp

k_nlp.download()
```

This installs the Sejong, KAIST, and Penn symbolic resources used by both
K-POS analysis and K-Surf generation. Models are cached in your user
directory and found automatically; no manual archive extraction or
`models=` path is needed. Repeated calls reuse verified files. The model
resources are archived on [Zenodo](https://doi.org/10.5281/zenodo.24697757).

Archive downloads show a progress bar with transferred bytes, download speed,
and estimated time remaining when the file size is available. To hide it:

```python
k_nlp.download(progress=False)
```


The same setup is available from the command line:

```sh
python3 -m k_nlp download
```

For custom model directories, offline archives, and cache settings, see
[Model files](https://github.com/jungyeul/k-nlp/blob/main/docs/models.md).

## K-POS morphological analysis and POS tagging

K-POS is exposed through `kpos.analyze()`. Supply a Korean sentence to
recover the canonical morphemes and POS labels of each eojeol (a written
unit separated by whitespace):

```python
from k_nlp.kmorph import kpos

text = "그는 학교에 갔다."
analyses = kpos.analyze(text)

for word in analyses:
    tagged = "+".join(f"{form}/{tag}" for form, tag in word.morphemes)
    print(f"{word.surface}\t{tagged}")
```

Output with the trained Sejong rules + context model:

```text
그는    그/NP+는/JX
학교에  학교/NNG+에/JKB
갔다.   가/VV+았/EP+다/EF+./SF
```

The analyzer recovers `가/VV`, the past ending `았/EP`, and the final
ending `다/EF` from 갔다, where contraction obscures their written
boundaries. The attached period receives `SF`. Each result provides the
observed eojeol in `word.surface`, its preferred ordered form--tag pairs
in `word.morphemes`, and competing analyses in `word.candidates`.

### Select an annotation scheme

Sejong is the default (`pos="sejong"`). Select KAIST or Penn explicitly:

```python
kaist = kpos.analyze(text, pos="kaist")
penn = kpos.analyze(text, pos="penn")
```

For the sentence above, the trained models return these analyses:

| Eojeol | Sejong | KAIST | Penn Korean |
|---|---|---|---|
| 그는 | `그/NP+는/JX` | `그/npp+는/jxt` | `그/NPN+은/PAU` |
| 학교에 | `학교/NNG+에/JKB` | `학교/ncn+에/jca` | `학교/NNC+에/PAD` |
| 갔다. | `가/VV+았/EP+다/EF+./SF` | `가/pvg+었/ep+다/ef+./sf` | `가/VV+었/EPF+다/EFN+./SFN` |

The selected scheme determines morpheme boundaries, canonical forms,
and grammatical categories. The native analysis is preserved, including
representative forms such as Penn's `은/PAU` in the analysis of 그는.
These examples are predictions for this sentence, not fixed conversions
between tagsets.

The returned `SentenceAnalysis` is iterable and indexable and retains its
`pos` and model root. Slicing it preserves this metadata.

The default `rules` backend combines a chart over decomposed Hangul letters,
inverse realization rules, and productive guesses for unseen morphemes.
Forward generation checks each completed candidate against the observed
spelling. Contextual features from up to two neighboring eojeols on each
side rank the surviving analyses. Whole-eojeol analysis lookup is disabled.

Strings use whitespace eojeol boundaries. A list preserves explicitly
supplied eojeol boundaries:

```python
analyses = kpos.analyze(
    ["그는", "학교에", "갔다."], pos="sejong"
)
```

### Contextual Kanana reranking

The hybrid combines the symbolic contextual score with neural scores for
the verified candidate shortlist. Install the optional dependencies:

```sh
python3 -m pip install 'korean_nlp[kanana]'
```

```python
import k_nlp

k_nlp.download(backend="kanana")
analyses = kpos.analyze(
    "그는 학교에 갔다.", pos="penn", backend="kanana"
)
```

Kanana scores canonical character edits and native POS labels in sentence
context. It ranks the supplied candidates; an analysis excluded from the
shortlist remains unavailable to the reranker.

The optional download obtains our trained adapters and calibration from
Zenodo and the shared pretrained base from Hugging Face at the
pinned training revision. Both are cached. The base weights are approximately
4.17 GB. Our adapter archive is approximately 61.7 MB and contains the
trained Sejong, KAIST, and Penn models. All three share the same base.

Installing `korean_nlp[kanana]` installs the optional Python dependencies. The
separate `download(backend="kanana")` call installs the model resources.

`kpos.clear_cache()` releases references to cached analysis models.

## K-Surf surface generation

K-Surf is exposed through `ksurf.generate()`. It combines canonical morphemes
into written forms using the same linguistic rules that support candidate
construction and verification during analysis. These rules handle
contraction, stem alternation, irregular conjugation, and particle and ending
allomorphs. Corpus-specific adapters interpret native canonical forms while
preserving the supplied morphological analysis.

Sentence context supplies argument evidence for identifying the intended
lexeme, whose realization class determines its inflection. Compact
training-derived argument preferences and contextual probabilities supplement
the rules when the corresponding model files are available. Spelling
alternatives are kept separate from competing lexical readings.

### Generate from K-POS analyses

Pass the analysis records directly to K-Surf:

```python
from k_nlp.kmorph import kpos, ksurf

analyses = kpos.analyze("그는 학교에 갔다.")
sentence = ksurf.generate(analyses)
print(sentence.surface)
# 그는 학교에 갔다.
```

Generation reuses the annotation scheme and model root stored in the
analyses. Their observed surface strings are ignored; the sentence is
recomputed from its canonical morphemes and tags. When passing a bare list
of records instead, specify its annotation scheme explicitly.

### Generate from tagged morphemes

You can also supply a sentence of morphological analyses directly.
Spaces separate eojeols and `+` separates morphemes within each eojeol:

```python
from k_nlp.kmorph import ksurf

sentence = ksurf.generate(
    "그/NP+는/JX 나이/NNG+를/JKO 묻/VV+었/EP+다/EF"
)
print(sentence.surface)
# 그는 나이를 물었다
```

Sejong is the default. For other native schemes:

```python
print(ksurf.generate("좋/paa+ㄴ/etm", pos="kaist").surface)
# 좋은

print(ksurf.generate(
    "그/NPN+은/PAU 학교/NNC+에/PAD 가/VV+었/EPF+다/EFN",
    pos="penn"
).surface)
# 그는 학교에 갔다
```

Use nested `(form, tag)` pairs for morphemes containing literal `+` or
whitespace. No explicit argument list is required for lexical disambiguation.
If no preferred spelling can be selected, `sentence.surface` is `None`;
`sentence.unresolved` identifies the eojeols, and their `lexical_readings`
remain available for inspection.

### Generate without POS labels

Set `pos=None` to infer tags from the trained Sejong morpheme inventory
before realization:

```python
sentence = ksurf.generate(
    "그+는 나이+를 묻+었+다", pos=None
)
print(sentence.surface)
# 그는 나이를 물었다
```

Generation uses the symbolic engine and optional compact argument counts,
without loading a neural backbone.

## Reported evaluation

The following analysis results use each corpus's own test set. The default
backend is **Rules + context**; **Rules + Kanana** adds neural reranking.

| Corpus | Backend | Segmentation F1 | Exact full analysis |
|---|---|---:|---:|
| Sejong | Rules + context | 95.69% | 89.21% |
| Sejong | Rules + Kanana | 97.92% | 94.01% |
| KAIST | Rules + context | 93.09% | 79.25% |
| KAIST | Rules + Kanana | 94.92% | 84.67% |
| Penn | Rules + context | 93.26% | 87.25% |
| Penn | Rules + Kanana | 94.69% | 89.83% |

Segmentation F1 matches canonical morpheme forms in order using the longest
common subsequence. Exact full analysis requires the entire ordered
form--tag sequence to match. These are saved experimental results. The
optional adapter archive includes the trained models and development
calibration for all three schemes.

Generation uses the symbolic engine independently of Kanana. Evaluated from
reference morphemes and tags, with supported spelling variants accepted:

| Corpus | Gold-input generation |
|---|---:|
| Sejong | 99.75% |
| KAIST | 99.74% |
| Penn | 98.59% |

These are not analysis round-trip scores. Generation accepts spelling
variants of the selected reading, including contraction alternatives.
A surface recovered only under a different lexical reading remains an error.
See the reproduction notes and saved reports for the evaluation conditions.

## Command line

```sh
k-nlp download
k-nlp analyze --pos sejong '그는 학교에 갔다.'
k-nlp analyze --pos penn '그는 학교에 갔다.'
k-nlp generate '나서/VV+었/EP+다/EF'
k-nlp generate --pos kaist '좋/paa+ㄴ/etm'
k-nlp generate --untagged '나서+었+다'
python -m k_nlp --version
```

Commands return JSON, including eojeol-level analyses or generation decisions.
The older `k-morph --scheme penn ...` command and `KMorph` class remain
available for existing code.
The earlier `from k_nlp import kmorph, ksurf` imports also remain supported;
`kmorph.analyze()` delegates to `kpos.analyze()`. New code should use
`from k_nlp.kmorph import kpos, ksurf`.


## Reproduction and development

The three schemes have their own models and test sets. Sejong data originate
from the National Institute of Korean Language; the KAIST experiments use
UD Korean-Kaist v2.9, derived from the KAIST corpus; Penn Korean data are
distributed by the Linguistic Data Consortium. Raw corpus files and neural
weights remain outside Git and the Python distribution. The symbolic model companion is included separately under
`dist/model-assets/`, with its provenance and checksums.

- [Model files and inference requirements](https://github.com/jungyeul/k-nlp/blob/main/docs/models.md)
- [Corpus preparation and experimental commands](https://github.com/jungyeul/k-nlp/blob/main/docs/experiments.md)
- [Building and checking a release](https://github.com/jungyeul/k-nlp/blob/main/docs/releasing.md)
- [Completed experimental reports](https://github.com/jungyeul/k-nlp/tree/main/results)

```sh
python3 -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

## License

K-NLP source code is licensed under **Apache-2.0**. See
[LICENSE](https://github.com/jungyeul/k-nlp/blob/main/LICENSE) and
[NOTICE](https://github.com/jungyeul/k-nlp/blob/main/NOTICE). This release does
not bundle corpora or pretrained models. Licenses for external resources
apply separately; Kanana and KLUE-BERT weights retain their upstream
licensing conditions.
