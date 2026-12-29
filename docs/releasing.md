# Publishing a release

The GitHub release and PyPI use the same two files. Package builds and smoke tests run without PyPI credentials. Only the upload job can request a short-lived publishing identity.

## Build from a clean checkout

Use Python 3.11 in an empty virtual environment. Update the version in `pyproject.toml`, `evalintegrity/__init__.py` and `CITATION.cff` together. Run the [development checks](../CONTRIBUTING.md) and wait for the tagged commit to pass GitHub checks.

```sh
python -m pip install build twine
python -m build --outdir artifacts
python -m twine check --strict artifacts/*.whl artifacts/*.tar.gz
(cd artifacts && shasum -a 256 *.whl *.tar.gz > SHA256SUMS.txt)
```

Create an annotated `vX.Y.Z` tag and a GitHub release containing the wheel, source distribution and `SHA256SUMS.txt`. Keep the wheel first in the digest list. Both archive names use `evalintegrity_audit` with an underscore. The workflow checks the tag against the package version, verifies both files, runs the tests from the source archive and installs the wheel without network access.

## Verify and publish

Run `gh workflow run publish.yml --ref vX.Y.Z` using the actual release tag. The default is verification only. Check the run and confirm the upload job was skipped.

For a first release, register a [pending GitHub publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) in the PyPI account that will own the project. Use PyPI project `evalintegrity-audit`, GitHub repository `evalintegrity`, owner `RahmatullohToirov`, workflow `publish.yml` and environment `pypi`. PyPI authenticates the workflow without a stored PyPI token.

Once registration and verification are complete, run `gh workflow run publish.yml --ref vX.Y.Z -f publish=true`. A successful upload is permanent for that version. Check the file digests on PyPI and run `python -m pip install evalintegrity-audit==X.Y.Z` in a fresh environment. Confirm `evalintegrity --version` and `evalintegrity demo`.
