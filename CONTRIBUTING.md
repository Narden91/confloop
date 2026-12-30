# Contributing to `confloop`

Thank you for contributing to `confloop`. Keep changes small, typed, and verified against the invariants below.

## Development Setup

Clone the repository and create a virtual environment with editable development dependencies:

```bash
git clone https://github.com/Narden91/confloop.git
cd confloop
python -m venv .venv
```

Activate `.venv` and install in editable mode:

```bash
# Linux / macOS
.venv/bin/python -m pip install -e ".[dev]"

# Windows PowerShell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

With `uv`:

```bash
uv pip install -e ".[dev]"
```

## Quality Gates

Run these checks from the repository root before opening a pull request:

```bash
ruff check .
mypy --strict src/confloop
pytest -W error --cov=confloop --cov-fail-under=90
python paper/verify_paper.py
```

All four commands must pass with zero warnings and zero errors.

## Architectural Invariants

1. **Core dependency and LOC budget**: Pure `NumPy` + `SciPy` core modules (`src/confloop/*.py`, excluding `src/confloop/adapters/`) must stay at or below **3,000 non-empty lines** (`<= 3,000` LOC) and depend only on `numpy>=1.26` and `scipy>=1.13`.
2. **Zero heavy imports at import time**: Importing `confloop` or `confloop.adapters` must never load `torch`, `scikit-learn`, `botorch`, `gpytorch`, `ribs`, `pandas`, `matplotlib`, or `mujoco`. Load optional adapter packages lazily inside adapter functions or methods via `_require_optional`.
3. **Anti-leakage contracts**:
   - Call `reject_guarded(...)` on public inputs so `GuardedLabels` cannot enter non-metric modules.
   - Validate disjoint unit IDs with `check_disjoint_units` when splits must remain independent.
   - Enforce chronological order in exact `int64` nanoseconds via `check_chronological_timestamps` (reject `NaT`).
   - Keep optimizer, calibrator, and diagnostic RNG streams separate via `IsolatedRNGStreams`.
4. **Warning hygiene**: Do not silence `UserWarning` in tests unless testing that exact warning with `pytest.warns(...)`. Pass separate validation splits (`val_pred_returns`, `val_raw_spreads`, `val_unit_ids`) in calibration examples and tests.

## Testing Optional Adapters

Optional adapters (`confloop[qd]`, `confloop[bo]`, `confloop[sk]`, `confloop[torch]`) are verified against real packages in the Linux CI job `adapters-real-deps`:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[qd,bo,sk,torch,dev]"
pytest -W error -rs tests/test_adapters.py
```

Real-dependency tests in `tests/test_adapters.py` use `pytest.importorskip(...)` so local runs skip cleanly when an optional extra is not installed, while CI enforces zero skipped adapter tests.
