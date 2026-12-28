# Architecture

`confloop` separates closed-loop statistical control from model training, neural architectures, and simulators. All core logic runs on standard `NumPy` arrays and `SciPy` special/statistical routines in under 1,800 lines of strictly typed Python.

## Design Principles

1. **Zero heavy core dependencies**: Core installation requires only `numpy>=1.26` and `scipy>=1.13` on Python `>=3.10`. Packages such as `torch`, `scikit-learn`, `botorch`, `ribs`, and `mujoco` are never imported by core modules; subprocess import isolation tests verify this invariant.
2. **Flat public interface**: Top-level `confloop` exports 6 classes, 4 core functions, and `__version__`. Supporting types and diagnostic utilities live in dedicated submodules.
3. **Strict static typing**: The package includes `py.typed` (PEP 561) and passes `mypy --strict src/confloop` and `ruff check .` with zero warnings.
4. **Fail-fast anti-leakage checks**: Unit-ID overlap, non-monotonic timestamps, lookahead delayed updates, and guarded diagnostic labels raise explicit errors (`ValueError` or `LeakageError`) instead of silently corrupting calibration state.
5. **Immutable artifacts**: Split objects, decision records, and calibrated `MondrianTable` arrays are frozen dataclasses or read-only `NumPy` arrays (`write=False`).

## Package Layout

```text
confloop/
├── pyproject.toml              # Build config (hatchling), core deps, optional extras, tool settings
├── LICENSE                     # MIT License
├── CITATION.cff                # Machine-readable citation metadata
├── README.md                   # Quickstart, badges, operator table, validity overview
├── docs/                       # User and architecture documentation
├── src/confloop/
│   ├── __init__.py             # Flat public API (24 LOC)
│   ├── py.typed                # PEP 561 marker
│   ├── _contracts.py           # Shared validators, LeakageError, GuardedLabels, RNG streams (209 LOC)
│   ├── selection.py            # Batch conformal selection: C-thin vs C-rank (203 LOC)
│   ├── mondrian.py             # Episode-isolated Mondrian PAC calibrator & serialization (372 LOC)
│   ├── tracking.py             # Delayed Phase-ACI+, CalSelectPlus, MatchedClockControls, weighted quantile (450 LOC)
│   ├── cascade.py              # BettingCUSUM, GuardBandDeferral, ConformalCascadeGate (225 LOC)
│   └── metrics.py              # Read-only diagnostic metrics (262 LOC)
└── tests/
    ├── test_selection.py       # Hypothesis FDR property checks + C-rank negative control
    ├── test_mondrian.py        # 1,000-draw PAC Monte Carlo + unit-ID isolation checks
    ├── test_tracking.py        # Delayed shift stability (K in {1, 24, 96}) + lookahead checks
    ├── test_cascade.py         # Optional-stopping BettingCUSUM + JCGM 101/106 non-shrinkage checks
    ├── test_leakage.py         # GuardedLabels blocking + IsolatedRNGStreams reproducibility
    └── test_isolation.py       # Clean subprocess import check blocking heavy optional dependencies
```

Total core source across `src/confloop/` is `1,745` lines (`< 1,800` LOC budget).

## Module Dependency Graph

Every operator module depends only on `numpy` (and `scipy` where needed) plus the shared internal contract layer `_contracts.py`. There are zero cross-dependencies between the four operator modules, and `metrics.py` is strictly read-only.

```mermaid
flowchart TB
    init["confloop/__init__.py (Flat Public Exports)"]
    sel["selection.py"]
    mon["mondrian.py"]
    trk["tracking.py"]
    cas["cascade.py"]
    met["metrics.py (Read-Only Diagnostics)"]
    con["_contracts.py (Validators, GuardedLabels, RNG, Timestamps)"]

    init --> sel
    init --> mon
    init --> trk
    init --> cas
    sel --> con
    mon --> con
    trk --> con
    cas --> con
    met --> con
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
    Eval-->>Eval: Compute coverage, Winkler, FDP/FCR, AURC, MBB CI
```

## Immutability and Serialization

- **Frozen outputs**: `BatchSplit`, `SelectionResult`, `MondrianTable`, `GuardDecision`, and `CascadeDecision` are immutable `@dataclass(frozen=True)` records.
- **Read-only arrays**: `BatchSplit` arrays (`cal_index`, `test_index`, `tie_keys`), `MondrianTable` arrays (`bin_edges`, `scales`, `cal_scores`), and `GuardedLabels` buffers have `arr.setflags(write=False)` so callers cannot mutate internal state in place.
- **JSON-safe tables**: `MondrianTable.to_dict()` encodes finite floats and `±inf` (`"inf"`, `"-inf"`) into plain Python primitives while rejecting `NaN`. `MondrianTable.from_dict()` restores the table with read-only NumPy arrays.

## Optional Dependencies and Isolation

Optional ecosystem groups (`qd`, `bo`, `sk`, `torch`) are declared under `[project.optional-dependencies]` in `pyproject.toml`:

- Core modules never import any optional package.
- `tests/test_isolation.py` installs a custom `sys.meta_path` import blocker rejecting `torch`, `sklearn`, `ribs`, `botorch`, and `mujoco`, then imports `confloop` and exercises all four core operators and metrics in a fresh subprocess.
