# Model files

The pip distribution includes the Python code, rule engine, and lexical
TSV resources. Trained files are kept separately so symbolic generation
stays lightweight and optional backbones are loaded only when requested.
No model files are downloaded automatically by K-NLP's public API.

## Operations that work without model files

```python
from k_nlp import ksurf
ksurf.generate("나서/VV+었/EP+다/EF").surface
ksurf.generate("좋/paa+ㄴ/etm", pos="kaist").surface
ksurf.generate("그/NPN+은/PAU", pos="penn").surface
```

Tagged sentence generation extracts lexical evidence from the supplied
morphemes using the included resources. If `realization/` argument counts
are present, they supplement this evidence. Their absence does not prevent
tagged generation; unresolved lexical readings remain explicit.

## Symbolic analysis and untagged generation

Point `models=` or `K_NLP_MODELS` to a root with this layout:

```text
models/
  sejong/
    native.json.gz
    counts.json.gz
    upos.json.gz
    legacy-reranker.json.gz
  kaist/
    native.json.gz
    counts.json.gz
    upos.json.gz
    reranker.json.gz
  penn/
    native.json.gz
    counts.json.gz
    upos.json.gz
    reranker.json.gz
  realization/
    sejong-arguments.json.gz
    kaist-arguments.json.gz
    penn-arguments.json.gz
```

Only the requested scheme is loaded. A reranker is used when present;
without one, the available base ranking is used. Untagged generation
requires only the selected morpheme inventory (`sejong/native.json.gz`
for the public `pos=None` interface). It does not construct an analysis
chart or load a neural model. Model files must come from a trusted source.

The repository includes the separate symbolic model bundle at
`dist/model-assets/k_nlp-symbolic-models-0.1.0.tar.gz`. From the repository
root, extract it before the first analysis call:

```sh
tar -xzf dist/model-assets/k_nlp-symbolic-models-0.1.0.tar.gz
```

This creates the `models/` layout above. If you installed from PyPI without
a repository checkout, obtain the
[model bundle](https://github.com/jungyeul/k-nlp/raw/refs/heads/main/dist/model-assets/k_nlp-symbolic-models-0.1.0.tar.gz),
then extract it in your working directory:

```sh
tar -xzf k_nlp-symbolic-models-0.1.0.tar.gz
```

Use `models="models"` from that directory, or pass the absolute path to the
extracted root. Relative paths are interpreted from the process's current
working directory. The first analysis call builds an inverse index; later
calls reuse the cached model.

The bundle contains the Sejong, KAIST, and Penn symbolic models and compact
argument evidence. It includes no corpus documents or neural weights. Its
`models/manifest.json` records file hashes and schemes. These assets retain
the provenance and applicable conditions of their source corpora. The pip
wheel and source distribution remain independent of this model companion.

The reproduction repository prepares and trains the models:

```sh
python -m k_nlp.morph.train --scheme kaist --data .data --models models
python -m k_nlp.morph.train --scheme penn --data .data --models models
python scripts/train_sejong.py --dataset "$CLEANED_SEJONG" --models models
python -m k_nlp.morph.train_lexical --schemes sejong kaist penn --data .data --models models
```

See `experiments.md` for data preparation and the frozen experiment settings.

## Kanana and Stanza

Kanana analysis needs the symbolic files plus these scheme-specific files:

```text
models/kanana/<scheme>/config.json
models/kanana/<scheme>/calibration.json
models/kanana/<scheme>/adapter.pt
```

The adapter declares the pretrained backbone and revision. Kanana obtains
that backbone through Hugging Face; set `K_NLP_OFFLINE=1` to require cached
files. Installing `k_nlp[kanana]` installs Python dependencies only.

Stanza needs its scheme-specific `config.json`, `morphemes.json.gz`, trained
tokenizer, POS model, canonical decoder, and files named in that configuration.
The file paths are relative to `models/stanza/<scheme>/`. This pipeline does
not download missing checkpoints automatically. Use the training commands
in `experiments.md` to reproduce them from authorized source corpora.

The pip release does not contain neural checkpoints. Generation remains
independent of these optional neural analysis backends.
