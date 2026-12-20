# Contributing

Thanks for your interest in the Data Analysis Platform.

## Ground rules

1. **Zero dependencies.** Everything must run on the Python 3.10+
   standard library alone. A change that imports a third-party package
   will not be merged.
2. **One engine, one module, one test file.** New capability goes into
   the matching module in `src/` (or a new self-contained module) with
   tests in the matching `tests/test_*.py` file.
3. **Explicit missing-value semantics.** `None`, `NaN` and recognised
   missing tokens must never be silently treated as zero.
4. **Deterministic behaviour.** Stable ordering everywhere; anything
   random takes a seed parameter.

## Development workflow

```bash
git clone https://github.com/marbdalftah72-spec/data-analysis-platform.git
cd data-analysis-platform

# Run the full suite (504 tests)
python3 -m unittest discover -s tests

# Run one engine's tests while iterating
python3 -m unittest tests.test_query -v

# Smoke-test the examples and CLI
python3 examples/quickstart.py
python3 src/server_cli.py demo --rows 5 --format table
```

## Pull requests

- Keep changes focused: one engine or one fix per PR.
- Add or update tests for every behaviour change; the full suite must
  stay green.
- Update the README feature table / `docs/api.md` when the public
  surface changes, and make sure any example you add actually runs.
- Describe *what* changed and *why* in the PR body, including the test
  command you ran and its result.

## Reporting issues

Include the Python version, the exact command or snippet, the input
data shape, and the full traceback or unexpected output. A minimal
reproduction using the demo dataset
(`python3 src/server_cli.py demo --output demo.csv`) is ideal.
