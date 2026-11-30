# Building and checking a release

The distribution and import name are both `k_nlp`. Packaging tools normalize
hyphens and underscores internally; wheel filenames use the underscore.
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
python3 -m twine check --strict dist/*.whl dist/*.tar.gz
```

The wheel contains the rule engine and required lexical TSV files. The
source distribution additionally includes tests, reproduction scripts,
and documentation. Corpora, model weights, evaluation outputs, caches,
and local machine information are excluded from both distributions.

## Test the installed wheel

Use a fresh environment and work outside the checkout:

```sh
python3 -m venv /tmp/k-nlp-wheel-test
/tmp/k-nlp-wheel-test/bin/python3 -m pip install /absolute/path/to/dist/k_nlp-0.1.0-py3-none-any.whl
/tmp/k-nlp-wheel-test/bin/python -I -c 'from k_nlp import ksurf; assert ksurf.generate("나서/VV+었/EP+다/EF").surface == "나섰다"'
/tmp/k-nlp-wheel-test/bin/k-nlp generate '나서/VV+었/EP+다/EF'
```

On Windows, use the environment's `Scripts` directory instead of `bin`.
Test the source distribution in another clean environment as well.
Model-dependent examples need the separately supplied trained model root.

## Publish after release approval

Preparation and validation do not upload anything. When the artifacts and
model availability have been reviewed, a maintainer can upload the exact
validated files using their own PyPI authentication:

```sh
python3 -m twine upload --repository testpypi dist/*.whl dist/*.tar.gz
# After testing the TestPyPI installation:
python3 -m twine upload dist/*.whl dist/*.tar.gz
```

Keep credentials in a credential manager or the publisher environment,
never in the repository. An upload command is supplied for the maintainer;
no publishing workflow is enabled automatically by this preparation.

Code is Apache-2.0 licensed. Separate model assets need their own provenance
and terms; a source license does not replace upstream corpus/backbone terms.
