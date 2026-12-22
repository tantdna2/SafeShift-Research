# Install and verify

## Choose a starting point

| Goal | Requirements | First step |
|---|---|---|
| Explore the interface | A local browser | Extract the ZIP and open [Studio](../demo/studio.html). |
| Check tables or select a synthetic queue | Python 3.11, no runtime packages | Run the [quick start](../README.md#quick-start) from the directory containing `pyproject.toml`. |
| Import the library from another project | Python and pip | Install in a fresh virtual environment below. |
| Run the full regression suite | Git checkout, Python and Node.js | Use the commands below from the checkout root. |

The verified environment is Windows with CPython 3.11.9, Node.js 24 and Chrome. Other platforms and versions remain unverified. No GPU, model weights or dataset are needed for these tasks.

## Install the library on Windows

In PowerShell, start in the checkout root. Use a fresh environment. Calling its Python directly avoids shell activation and changes to execution policy.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -I -c "import safeshift.evaluation.ct2_composite_recalculation"
```

The isolated build may fetch setuptools and wheel. A successful import exits silently. Only the `safeshift` namespace is installed. Keep the checkout for scripts, examples, configuration, tests, documentation and Studio files.

## Run checks in the checkout

```powershell
.\.venv\Scripts\python.exe -B -m scripts.verify_public_results
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Four tests require a withheld TRAIN anchor and one uses upstream history. These skips are expected. A missing Node.js executable can cause further skips. The [CI workflow](../.github/workflows/ci.yml) describes the Windows job. Hosted execution is pending.

If Python cannot find `scripts` or `examples`, check that the current directory contains those directories. A ZIP has no Git metadata. Use the aggregate verifier in a ZIP and a Git checkout for repository-dependent tests.

[Reproduction levels](reproducibility.md) · [Studio guide](studio.md)
