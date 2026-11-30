# K-NLP

**K-Morph = K-POS + K-Surf**

Korean morphological analysis, native POS tagging, and surface generation.
Select **Sejong**, **KAIST**, or **Penn Korean** annotation conventions.
The native morpheme boundaries, forms, and POS categories are preserved.

## Installation

Python 3.10 or later:

```sh
pip install k_nlp
```

For a locally built release, install its wheel instead:

```sh
pip install dist/k_nlp-0.1.0-py3-none-any.whl
```

The base package has no third-party Python dependencies. It includes the
K-Surf rules and lexical resources. **Trained corpus models are separate**;
analysis and untagged generation need model files supplied through `models=`
or the `K_NLP_MODELS` environment variable. Tagged generation works immediately
without a model download or neural backbone.

## Generate a sentence

```python
from k_nlp import ksurf

sentence = ksurf.generate(
    "그/NP+는/JX 나이/NNG+를/JKO 묻/VV+었/EP+다/EF"
)
print(sentence.surface)  # 그는 나이를 물었다
```

Sejong is the default. For other native schemes:

```python
ksurf.generate("좋/paa+ㄴ/etm", pos="kaist").surface
# 좋은

ksurf.generate("그/NPN+은/PAU 학교/NNC+에/PAD 가/VV+었/EPF+다/EFN", pos="penn").surface
# 그는 학교에 갔다
```

Spaces separate eojeols and `+` separates morphemes within each eojeol.
Use nested `(form, tag)` pairs for morphemes containing literal `+` or
whitespace. Tagless input explicitly requests tag inference:

```python
ksurf.generate(
    "그+는 나이+를 묻+었+다", pos=None, models="models"
).surface
```

This uses the trained Sejong morpheme inventory to infer tags. Sentence
context supplies argument evidence for lexical selection. No explicit
argument list is required. If no preferred spelling can be selected,
`sentence.surface` is `None`; `sentence.unresolved` identifies the eojeols,
and their `lexical_readings` remain available for inspection.

## Analyze a sentence

Install the separately trained models as described in [Model files](https://github.com/jungyeul/k-nlp/blob/main/docs/models.md):

```python
from k_nlp import kmorph, ksurf

analyses = kmorph.analyze("그는 학교에 갔다.", models="models")
for word in analyses:
    print(word.surface, word.morphemes)

sentence = ksurf.generate(analyses)
print(sentence.surface)
```

Select `pos="kaist"` or `pos="penn"` in `kmorph.analyze()` to use that
scheme. `SentenceAnalysis` is iterable and indexable and retains its `pos`
and model root. Generation reuses those settings automatically and ignores
the records' observed spellings. Slicing an analysis retains its metadata;
passing a bare list of records instead requires specifying its scheme.

The default analysis backend is `rules`: the inverse Hangul-letter chart,
productive guesses, contextual ranking, and forward verification. It
disables whole-eojeol analysis lookup. A string preserves whitespace eojeol
boundaries with the rules and Kanana backends. Supply a list of eojeols to
preserve explicit boundaries with every backend.

## Optional neural backends

```sh
pip install 'k_nlp[kanana]'
# Or, for the comparison pipeline:
pip install 'k_nlp[stanza]'
```

```python
analyses = kmorph.analyze(
    "그는 학교에 갔다.", pos="sejong",
    backend="kanana", models="models"
)
```

The trained Kanana adapters and their pretrained backbone are separate
from the pip package. Installing an extra installs dependencies, not
trained model files. The Stanza backend additionally supports sentence
boundary prediction:

```python
sentences = kmorph.analyze_sentences(
    "그는 학교에 갔다. 나는 집에 왔다.",
    pos="kaist", models="models"
)
```

Generation uses the symbolic engine and optional compact argument counts,
without loading Kanana, Stanza, Torch, or Transformers. `kmorph.clear_cache()`
releases references to cached analysis models. The earlier `KMorph` class
remains available for explicit model instances and existing code.

## Command line

```sh
k-nlp generate '나서/VV+었/EP+다/EF'
k-nlp generate --pos kaist '좋/paa+ㄴ/etm'
k-nlp generate --untagged --models models '나서+었+다'
k-nlp analyze --pos penn --models models '그는 학교에 갔다.'
python -m k_nlp --version
```

Commands return JSON, including eojeol-level generation decisions.
The older `k-morph --scheme penn ...` command remains supported.

## Reproduction and development

The three schemes have their own models and test sets. Source data and
trained weights are kept outside Git and the Python distribution.

- [Model files and inference requirements](https://github.com/jungyeul/k-nlp/blob/main/docs/models.md)
- [Corpus preparation and experimental commands](https://github.com/jungyeul/k-nlp/blob/main/docs/experiments.md)
- [Building and checking a release](https://github.com/jungyeul/k-nlp/blob/main/docs/releasing.md)
- [Completed experimental reports](https://github.com/jungyeul/k-nlp/tree/main/results)

```sh
pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

## License

K-NLP source code is licensed under **Apache-2.0**. See [LICENSE](https://github.com/jungyeul/k-nlp/blob/main/LICENSE)
and [NOTICE](https://github.com/jungyeul/k-nlp/blob/main/NOTICE). This release does not bundle corpora or pretrained
models. Licenses for external resources apply separately; in particular,
Kanana and KLUE-BERT weights retain their upstream licensing conditions.
