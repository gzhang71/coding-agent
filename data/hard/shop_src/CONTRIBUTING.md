# Contributing

* Run `pre-commit run --all-files` before pushing; CI runs `ruff check`, `ruff format --check` and `pytest`.
* Money is handled as `Decimal`, never `float`. Round to cents with `ROUND_HALF_UP`.
* Public functions have type hints and a Google-style docstring.
* Use the `logging` module (`logger = logging.getLogger(__name__)`), never `print`.
* Raise `ValueError` for bad arguments; don't return sentinel values like `-1` or `None`.
* Every bug fix comes with a regression test in `tests/`.
* Commit messages: `<area>: <summary>` in the imperative, e.g. `pricing: round discounts half-up`.
