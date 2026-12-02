# Model release on Zenodo

The pip package contains the library and linguistic resources. Our model
files are released separately; `k_nlp.download()` installs them in a user
cache. The original pretrained Kanana base stays on Hugging Face.

## Prepared upload files

The model archives and their README are published in
[Zenodo record 24697757](https://doi.org/10.5281/zenodo.24697757):

| File | Contents | Size |
|---|---|---:|
| `k_nlp-symbolic-models-0.1.0.tar.gz` | Sejong, KAIST, and Penn symbolic models and argument evidence | 24.4 MB |
| `k_nlp-kanana-adapters-0.1.1.tar.gz` | Sejong, KAIST, and Penn trained adapters, native model configuration, and calibration | 61.7 MB |
| `SHA256SUMS` | Checksums of those two archives | Text file |
| `README.md` | Documentation for the model resources | Text file |

The symbolic data version remains 0.1.0 because its learned parameters are
unchanged. The package version 0.1.1 adds the download/cache interface.
No corpus documents, Stanza models, or pretrained Kanana base weights are
included in these archives. The neural archive contains the completed
Sejong, KAIST, and Penn adapters and their development-selected calibration. The Sejong checkpoint
comes from the earlier full-training experiment; no retraining is required.

## Public model downloads

The package catalog at `src/k_nlp/_model_releases.json` uses the direct
file URLs returned by the public Zenodo record API. Both archive SHA-256
values remain pinned to the prepared release. The record landing page is
<https://doi.org/10.5281/zenodo.24697757>.

For future model updates, publish a new record version, update the file URLs
and checksums in the catalog, and rebuild and verify the Python package.

Then the standard user workflow is:

```python
import k_nlp
from k_nlp.kmorph import kpos, ksurf

k_nlp.download()
analyses = kpos.analyze("그는 학교에 갔다.")
print(ksurf.generate(analyses).surface)
```

For the optional hybrid:

```sh
python3 -m pip install 'korean_nlp[kanana]'
```

```python
k_nlp.download(backend="kanana")
analyses = kpos.analyze("그는 학교에 갔다.", pos="penn", backend="kanana")
```

The second call obtains the adapters from Zenodo and uses
Hugging Face's cache for the pinned base `kakaocorp/kanana-nano-2.1b-base`
at revision `3d1ace1214dbebf52b9d2cd6f18b78857194d72b`. Its original
4.17 GB model weights need not be duplicated on Zenodo.
