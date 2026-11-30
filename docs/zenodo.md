# Model release on Zenodo

The pip package contains the library and linguistic resources. Our model
files are released separately; `k_nlp.download()` installs them in a user
cache. The original pretrained Kanana base stays on Hugging Face.

## Prepared upload files

The model archives are prepared under `output/releases/0.1.1/zenodo/`:

| File | Contents | Size |
|---|---|---:|
| `k_nlp-symbolic-models-0.1.0.tar.gz` | Sejong, KAIST, and Penn symbolic models and argument evidence | 24.4 MB |
| `k_nlp-kanana-adapters-0.1.1.tar.gz` | Sejong, KAIST, and Penn trained adapters, native model configuration, and calibration | 61.7 MB |
| `SHA256SUMS` | Checksums of those two archives | Text file |

The symbolic data version remains 0.1.0 because its learned parameters are
unchanged. The package version 0.1.1 adds the download/cache interface.
No corpus documents, Stanza models, or pretrained Kanana base weights are
included in these archives. The neural archive contains the completed
Sejong, KAIST, and Penn adapters and their development-selected calibration. The Sejong checkpoint
comes from the earlier full-training experiment; no retraining is required.

## Publish the record

1. Sign in at https://zenodo.org and create a new upload.
2. Upload the two archives and their checksum file.
3. Describe the resource as K-Morph Korean morphological analysis and generation model resources. Add the actual authors and affiliations, version information, corpus provenance, and source repository URL.
4. Specify the licenses appropriate to the model assets. The Apache-2.0 code license is separate from external resources. Kakao's original Kanana base is CC BY-NC 4.0; record its model URL and pinned revision in the description.
5. Publish the record and obtain its DOI and actual file-download URLs.

Zenodo upload instructions: https://help.zenodo.org/docs/deposit/create-new-upload/

## Connect the library

Set `rules.url` and `kanana.url` in `src/k_nlp/_model_releases.json` to the
actual public archive URLs. Retain the existing SHA-256 values. Use the
archive file links, which return bytes, rather than the DOI landing page.
Rebuild and check the package before publishing version 0.1.1 to PyPI.

Then the standard user workflow is:

```python
import k_nlp
from k_nlp import kmorph, ksurf

k_nlp.download()
analyses = kmorph.analyze("그는 학교에 갔다.")
print(ksurf.generate(analyses).surface)
```

For the optional hybrid:

```sh
python3 -m pip install 'k_nlp[kanana]'
```

```python
k_nlp.download(backend="kanana")
analyses = kmorph.analyze("그는 학교에 갔다.", pos="penn", backend="kanana")
```

The second call obtains the adapters from Zenodo and uses
Hugging Face's cache for the pinned base `kakaocorp/kanana-nano-2.1b-base`
at revision `3d1ace1214dbebf52b9d2cd6f18b78857194d72b`. Its original
4.17 GB model weights need not be duplicated on Zenodo.
