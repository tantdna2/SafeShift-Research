# Installation and tests

The HTML presets need only a local browser. For Python work, start in the Git checkout root. The CPU library uses the standard library. This candidate was exercised on Windows with CPython 3.11.9. Other platforms and Python versions remain unverified.

In a fresh virtual environment, install the library and check that the installed package imports independently of the checkout.

```shell
python -m pip install .
python -I -c "import safeshift.evaluation.ct2_composite_recalculation"
python -m pip check
```

The build backend needs setuptools and wheel. Isolated installation may fetch build requirements. Only `safeshift` and its subpackages are installed. Keep the checkout for scripts, examples, configuration, tests, documentation and demo files. No console aliases are installed.

```shell
python -B -m unittest discover -s tests -v
python -B -m scripts.verify_public_results
```

Use Git for repository checks and Node.js for the JavaScript regression tests. Four checks use a withheld TRAIN anchor and one depends on upstream history. A skip does not verify those inputs. Local CI also checks the built library, the figure and synthetic commands. The workflow file is a proposed hosted configuration.

[Reproduction levels](reproducibility.md) · [Studio](studio.md)
