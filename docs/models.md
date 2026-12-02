# Model files

The pip package contains code, linguistic rules, and lexical resources.
Install trained resources separately with the library's download function.

## Default analysis and generation

```python
import k_nlp
from k_nlp.kmorph import kpos, ksurf

k_nlp.download()
analyses = kpos.analyze("그는 학교에 갔다.")
print(ksurf.generate(analyses).surface)
print(ksurf.generate("그+는 나이+를 묻+었+다", pos=None).surface)
```

The default download installs all three symbolic models (Sejong, KAIST,
and Penn) plus compact argument evidence, approximately 24 MB compressed.
It does not fetch a neural model. Downloads are checked against the pinned
archive SHA-256 and the per-file manifest, then installed in a user cache.
Repeated calls reuse intact files. No manual `tar` command is required.

Archive progress is displayed automatically in terminals and notebooks.
Use `k_nlp.download(progress=False)` or `k-nlp download --no-progress` to
hide archive transfer bars. Cached resources do not display a transfer bar.
Terminal progress goes to stderr, leaving command-line JSON output intact.
The optional Hugging Face base download retains its own progress settings;
`HF_HUB_DISABLE_PROGRESS_BARS=1` hides those bars.


The default cache is `~/.cache/k_nlp/models`. `K_NLP_HOME` changes its parent;
`K_NLP_MODELS` selects a model root directly. Explicit `models=` arguments
take precedence over both. Cache lookup is independent of the working
directory. Corpus-native canonical forms and tags remain unchanged.

Tagged generation can also use the included rules without downloading
counts. The downloaded argument resources supplement lexical decisions.

## Optional Kanana reranking

Install the optional Python dependencies, then download the neural resources:

```sh
python3 -m pip install 'korean_nlp[kanana]'
```

```python
import k_nlp
from k_nlp.kmorph import kpos

k_nlp.download(backend="kanana")
analyses = kpos.analyze("그는 학교에 갔다.", pos="penn", backend="kanana")
```

The downloader installs the symbolic resources if needed, obtains the
trained adapters and calibration from Zenodo, and uses Hugging
Face to obtain `kakaocorp/kanana-nano-2.1b-base` at revision
`3d1ace1214dbebf52b9d2cd6f18b78857194d72b`. The shared base is approximately
4.17 GB. The combined adapter archive is approximately 61.7 MB and contains
Sejong (26.6 MB), KAIST (20.5 MB), and Penn (19.7 MB) adapters before
compression. All three use the same pinned base.

The original Kanana base remains on Hugging Face under its upstream
CC BY-NC 4.0 license. It is not duplicated in our adapter archive. The
pip extra installs dependencies; the download function obtains model files.

## Local archives and offline use

An existing archive can be installed through the same interface:

```python
k_nlp.download(source="dist/model-assets/k_nlp-symbolic-models-0.1.0.tar.gz")
```

The public model archives are published in
[Zenodo record 24697757](https://doi.org/10.5281/zenodo.24697757).
Their direct file URLs and pinned checksums are stored in
`src/k_nlp/_model_releases.json`. Supplying a local archive avoids the
network download while retaining the same integrity checks.

For a custom archive, supply its expected SHA-256 explicitly. `models=`
selects another installation root; pass that same root to inference or
set `K_NLP_MODELS`. Existing different resources are replaced only with
`force=True`. `K_NLP_OFFLINE=1` prevents remote downloads. With Kanana,
`backbone=False` installs an adapter archive without obtaining the base.

## Reproduction

The downloader returns a model root with the existing native format:

```text
models/
  sejong/    native.json.gz, counts.json.gz, upos.json.gz, legacy-reranker.json.gz
  kaist/     native.json.gz, counts.json.gz, upos.json.gz, reranker.json.gz
  penn/      native.json.gz, counts.json.gz, upos.json.gz, reranker.json.gz
  realization/  <scheme>-arguments.json.gz
  kanana/    <scheme>/config.json, calibration.json, adapter.pt  (optional)
```

Model archives contain no corpus documents. Corpus preparation, training,
and fixed-set evaluation commands are retained in `experiments.md`.
Source corpora, pretrained backbones, and derived resources retain their
respective provenance and applicable conditions.
