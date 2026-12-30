# Architecture

`confloop` separates closed-loop statistical control from model training, neural architectures, and simulators. All core logic runs on standard `NumPy` arrays and `SciPy` special/statistical routines in a compact, modular, strictly typed Python package.

## Design Principles

1. **Zero heavy core dependencies**: Core installation requires only `numpy>=1.26` and `scipy>=1.13` on Python `>=3.10`. Packages such as `torch`, `scikit-learn`, `botorch`, `ribs`, `mujoco`, `pandas`, and `matplotlib` are never imported by core modules; subprocess import isolation tests verify this invariant.
2. **Flat public interface**: Top-level `confloop` exports core operators, anti-leakage contracts (`GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`), selection/quantile/FCR utilities, and `__version__`. Supporting types, diagnostics, and lazy ecosystem adapters live in dedicated submodules.
3. **Strict static typing**: The package includes `py.typed` (PEP 561) and passes `mypy --strict src/confloop` and `ruff check .` with zero warnings.
4. **Fail-fast anti-leakage checks**: Unit-ID overlap, non-monotonic timestamps (exact to `1 ns` for `datetime64[ns]`), lookahead delayed updates, and nested `GuardedLabels` raise explicit errors (`ValueError` or `LeakageError`) instead of silently corrupting calibration state.
5. **Immutable artifacts**: Split objects, decision records, and calibrated `MondrianTable` arrays are frozen dataclasses or read-only `NumPy` arrays (`write=False`).

## Package Layout

```text
confloop/
├── pyproject.toml              # Build config (hatchling), core deps, optional extras, tool settings
├── LICENSE                     # MIT License
├── CITATION.cff                # Machine-readable citation metadata
├── CONTRIBUTING.md             # Contributor setup, quality checks, and architectural invariants
├── CHANGELOG.md                # Release history
├── README.md                   # Quickstart, badges, operator table, validity overview
├── docs/                       # User and architecture documentation
├── src/confloop/
│   ├── __init__.py             # Flat public API
│   ├── py.typed                # PEP 561 marker
│   ├── _contracts.py           # Shared validators, LeakageError, GuardedLabels, RNG, int64 ns timestamps
│   ├── contracts.py            # Public anti-leakage and RNG contract exports
│   ├── selection.py            # Batch conformal selection: C-thin/C-rank, weighted p-values, BH FCR intervals
│   ├── mondrian.py             # Episode-isolated Mondrian PAC calibrator (symmetric/asymmetric) & serialization
│   ├── tracking.py             # Delayed Phase-ACI+, CalSelectPlus (multi-fold), MatchedClockControls, weighted quantile
│   ├── cascade.py              # online_conformal_pvalue, BettingCUSUM, GuardBandDeferral, CascadeGate
│   ├── metrics.py              # Read-only diagnostic metrics (circular MBB, worst-group coverage, pinball, etc.)
│   └── adapters/               # Lazy optional adapters (loaded only on explicit submodule import/call)
│       ├── __init__.py         # Lazy PEP 562 submodule loader (zero eager imports)
│       ├── _utils.py           # Shared lazy optional-dependency importer
│       ├── ribs.py             # pyribs ask/tell conformal wrapper (confloop[qd])
│       ├── botorch.py          # BoTorch posterior wrapper (confloop[bo])
│       ├── sklearn.py          # scikit-learn regressor wrapper (confloop[sk])
│       └── torch.py            # PyTorch ensemble & Mondrian tensor helpers (confloop[torch])
└── tests/
    ├── test_contracts.py       # Public contracts, 2026+ datetime64[ns], recursive reject_guarded
    ├── test_selection.py       # Hypothesis FDR property checks, C-rank negative control, weighted/FCR
    ├── test_mondrian.py        # 1,000-draw PAC Monte Carlo, asymmetric CQR, full calibrator JSON round-trip
    ├── test_tracking.py        # Delayed shift stability, datetime64[ns], max_pending, multi-fold CalSelectPlus
    ├── test_cascade.py         # Multi-kappa/Page-CUSUM, state_dict, w_guard, decide_batch, Welch-Satterthwaite
    ├── test_metrics.py         # Hypothesis invariants, circular MBB, worst-group coverage, pinball loss
    ├── test_adapters.py        # Lazy import checks, mock tests, and real-dependency adapter integration tests
    ├── test_leakage.py         # GuardedLabels blocking + IsolatedRNGStreams reproducibility
    ├── test_numerical_edges.py # Adversarial precision, extreme magnitudes, degenerate inputs, mutation invariants
    └── test_isolation.py       # Clean subprocess import check blocking heavy optional dependencies
```

## Module Dependency Graph

Every core operator module depends only on `numpy` (and `scipy` where needed) plus the shared internal contract layer `_contracts.py`. There are zero cross-dependencies between the four core operator modules, `metrics.py` is strictly read-only, and `adapters/` imports core operators lazily on demand without adding dependencies to the core package.

```mermaid
flowchart TB
    init["confloop/__init__.py (Flat Public Exports)"]
    pubcon["contracts.py (Public Contracts)"]
    sel["selection.py"]
    mon["mondrian.py"]
    trk["tracking.py"]
    cas["cascade.py"]
    met["metrics.py (Read-Only Diagnostics)"]
    con["_contracts.py (Validators, GuardedLabels, RNG, Timestamps)"]
    adp["adapters/ (Lazy Optional: ribs, botorch, sklearn, torch)"]

    init --> pubcon
    init --> sel
    init --> mon
    init --> trk
    init --> cas
    pubcon --> con
    sel --> con
    mon --> con
    trk --> con
    cas --> con
    met --> con
    adp -.-> sel
    adp -.-> mon
    adp -.-> cas
```

## Closed-Loop Execution Lifecycle

Across all four regimes, `confloop` enforces a strict separation between **calibration state**, **online decision state**, and **post-hoc diagnostic evaluation**:

```mermaid
sequenceDiagram
    participant Model as Predictor / Surrogate
    participant Op as confloop Operator
    participant Env as Environment / Oracle
    participant Eval as confloop.metrics (Read-Only)

    Model->>Op: Predictions + unit_ids / timestamps
    Op->>Op: Check disjoint units, causal time, reject GuardedLabels
    Op-->>Env: Selected batch / intervals / routing tier
    Env-->>Op: Observed labels (after delay K if applicable)
    Op->>Op: Update quantile or e-process state
    Env-->>Eval: GuardedLabels (held-out oracle)
    Eval-->>Eval: Compute coverage, worst-group, Winkler, pinball, FDP/FCR, AURC, MBB CI
```

## Immutability and Serialization

- **Frozen outputs**: `BatchSplit`, `SelectionResult`, `MondrianTable`, `GuardDecision`, and `CascadeDecision` are immutable `@dataclass(frozen=True)` records.
- **Read-only arrays**: `BatchSplit` arrays (`cal_index`, `test_index`, `tie_keys`), `MondrianTable` arrays (`bin_edges`, `scales`, `scales_lower`, `scales_upper`, `cal_scores`), and `GuardedLabels` buffers have `arr.setflags(write=False)` so callers cannot mutate internal state in place.
- **Versioned JSON serialization**:
  - `MondrianTable.to_dict()` / `from_dict()` (`schema_version=1`) and `MondrianHorizonCalibrator.to_dict(include_unit_ids=...)` / `from_dict()` serialize finite floats and `±inf` (`"inf"`, `"-inf"`) into JSON primitives while rejecting `NaN`.
  - `BettingCUSUM.state_dict()` / `load_state_dict()` checkpoint and restore multi-`kappa` mixture and Page-CUSUM e-detector states cleanly.

## Optional Adapters and Isolation

Optional ecosystem groups (`qd`, `bo`, `sk`, `torch`) are declared under `[project.optional-dependencies]` in `pyproject.toml` and wrapped in `src/confloop/adapters/`:

- `confloop.adapters.__init__` uses PEP 562 `__getattr__` so importing `confloop.adapters` performs zero eager submodule or third-party imports, while attribute access and `from confloop.adapters import *` load adapter modules lazily.
- Each adapter (`ribs`, `botorch`, `sklearn`, `torch`) calls the shared `_require_optional` helper in `adapters/_utils.py` inside function/method calls, raising `ImportError` with `pip install "confloop[<extra>]"` when the extra is missing.
- `tests/test_isolation.py` installs a custom `sys.meta_path` import blocker rejecting `torch`, `sklearn`, `ribs`, `botorch`, and `mujoco`, imports `confloop`, `confloop.contracts`, and `confloop.adapters` (plus its submodules), exercises all core operators and metrics, and confirms none of those packages (nor `pandas` or `matplotlib`) load in a fresh subprocess.
- The Linux `adapters-real-deps` CI job installs `pyribs`, `scikit-learn`, `botorch`, and CPU `torch`, running `tests/test_adapters.py` under `pytest -W error` with zero skipped tests allowed.
