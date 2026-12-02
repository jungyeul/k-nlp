# Building and checking a release

The PyPI distribution name is `korean_nlp`; Python imports use `k_nlp`.
The library is still called K-NLP, and its GitHub repository remains `k-nlp`.
Packaging tools normalize hyphens and underscores in distribution names.
The release version is defined once in `src/k_nlp/_version.py`.

## Prepare artifacts

The repository includes prebuilt wheel and source archives in `dist/`,
with `dist/SHA256SUMS` for verification. The separate symbolic model
companion is under `dist/model-assets/`; keep it separate from the two PyPI
upload files. Install the included wheel or run
`python3 -m pip install .` from the repository root to build from source.
To rebuild the release archives, follow the build steps below.

```sh
python3 -m pip install -e '.[dev]'
python3 -m unittest discover -s tests -v
python3 -m build
python3 -m twine check --strict dist/korean_nlp-0.1.1-py3-none-any.whl dist/korean_nlp-0.1.1.tar.gz
```

The wheel contains the rule engine and required lexical TSV files. The
source distribution additionally includes tests, reproduction scripts,
and documentation. Corpora, model weights, evaluation outputs, caches,
and local machine information are excluded from both distributions.

## Test the installed wheel

Use a fresh environment and work outside the checkout:

```sh
python3 -m venv /tmp/k-nlp-wheel-test
/tmp/k-nlp-wheel-test/bin/python3 -m pip install /absolute/path/to/dist/korean_nlp-0.1.1-py3-none-any.whl
/tmp/k-nlp-wheel-test/bin/python -I -c 'from k_nlp.kmorph import ksurf; assert ksurf.generate("나서/VV+었/EP+다/EF").surface == "나섰다"'
/tmp/k-nlp-wheel-test/bin/k-nlp generate '나서/VV+었/EP+다/EF'
```

On Windows, use the environment's `Scripts` directory instead of `bin`.
Test the source distribution in another clean environment as well.
For model-dependent checks, install the prepared archive with
`k_nlp.download(source="/absolute/path/to/model.tar.gz")`, then run analysis
and untagged generation without a `models=` argument.

## Configure model hosting

The 0.1.1 model release is published at
<https://doi.org/10.5281/zenodo.24697757>. The catalog contains direct file
URLs for the symbolic resources and all three Kanana adapters.

For a new model release, publish the archives on Zenodo and update each
public file URL and pinned SHA-256 in `src/k_nlp/_model_releases.json`.
Rebuild the package after editing the catalog. Test `k_nlp.download()` in
a clean environment outside the checkout, where no local archive can supply
a fallback, before uploading the pip release. See `zenodo.md` for the model
release contents and usage.

## Publish after release approval

Preparation and validation do not upload anything. When the artifacts and
model availability have been reviewed, a maintainer can upload the exact
validated files using their own PyPI authentication:

```sh
python3 -m twine upload --repository testpypi dist/korean_nlp-0.1.1-py3-none-any.whl dist/korean_nlp-0.1.1.tar.gz
# After testing the TestPyPI installation:
python3 -m twine upload dist/korean_nlp-0.1.1-py3-none-any.whl dist/korean_nlp-0.1.1.tar.gz
```

Keep credentials in a credential manager or the publisher environment,
never in the repository. The manual commands above use API-token authentication.

## Publish through GitHub Actions

The repository also provides `.github/workflows/publish.yml`, named
**Publish to PyPI** in the Actions tab. It runs only when a maintainer starts
it manually on `main`. Pushing commits does not publish a release.

For the first release, configure a pending GitHub Trusted Publisher at
<https://pypi.org/manage/account/publishing/> with these values:

| PyPI field | Value |
|---|---|
| Project name | `korean_nlp` |
| Owner | `jungyeul` |
| Repository name | `k-nlp` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

The workflow uses the dedicated GitHub environment `pypi`. Its settings
can be managed at <https://github.com/jungyeul/k-nlp/settings/environments>;
GitHub creates a referenced environment if it does not already exist.
Required reviewers can be configured there when release approval is needed.

Once the publisher is registered, open the repository's Actions tab,
choose **Publish to PyPI**, and use **Run workflow** on `main`.
The validation job verifies the current version's two committed release
files against `dist/SHA256SUMS` and compares the wheel's source and lexical
resources with `src/`. It checks metadata, installs the wheel, and runs the
tests outside the checkout. Refresh and commit the release artifacts and
checksums whenever package source changes.

Only those checked wheel and source archive files pass to the publishing
job. The symbolic companion, Kanana adapters, Stanza models, and corpus
files are not uploaded to PyPI. The publishing job obtains a short-lived
OpenID Connect credential; no saved PyPI API token is required. Registering
the publisher and starting the publishing workflow are separate actions.

Code is Apache-2.0 licensed. Separate model assets need their own provenance
and terms; a source license does not replace upstream corpus/backbone terms.
