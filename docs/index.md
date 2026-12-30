# `confloop` Documentation

`confloop` is a pure `NumPy` + `SciPy` library for closed-loop conformal prediction. It implements the statistical operators needed when predictions drive candidate selection, multi-step rollouts, delayed updates, or automated conformity deferral.

## Why Closed-Loop Conformal Prediction?

Standard split-conformal prediction relies on passive, exchangeable samples. Closed-loop systems break exchangeability in four concrete ways:

1. **Capacity-constrained selection**: Ranking discoveries by predicted score breaks post-selection exchangeability and inflates the False Discovery Rate (FDR).
2. **Correlated trajectories**: Treating correlated rollout steps as independent calibration points understates uncertainty and breaks per-regime coverage.
3. **Delayed periodic feedback**: Real labels arrive after a lag `K >= 1` while error scale varies periodically over time.
4. **Distribution shift and decision boundaries**: Fixed thresholds fail under drift, optional stopping inflates false alarms, and intervals straddling physical tolerances require explicit deferral.

`confloop` isolates one focused module for each regime, backed by read-only diagnostic metrics and built-in anti-leakage checks.

## Which Operator Do I Need?

| Closed-Loop Problem | Recommended Operator | Module | Guide |
| :--- | :--- | :--- | :--- |
| Select up to `capacity` candidates with conditional FDR `<= q` or FCR intervals | `BatchConformalSelector` (`strategy="thin"`), `weighted_lexicographic_pvalues`, `bh_fcr_intervals` | `confloop.selection` | [Operators](operators.md#1-batch-conformal-selection-confloopselection) |
| Calibrate per-horizon intervals across regimes with finite-sample PAC bounds | `MondrianHorizonCalibrator` (symmetric or `signed_residuals=True`) | `confloop.mondrian` | [Operators](operators.md#2-mondrian-horizon-calibration-confloopmondrian) |
| Track intervals on periodic series with feedback delay `K` | `DelayBlockTracker` (`Phase-ACI+`, `datetime64[ns]`, `max_pending`) | `confloop.tracking` | [Operators](operators.md#3-delayed-feedback-tracking-conflooptracking) |
| Choose calendar granularity or check clock confounding | `CalSelectPlus` (single/multi-fold CV), `MatchedClockControls` | `confloop.tracking` | [Operators](operators.md#3-delayed-feedback-tracking-conflooptracking) |
| Detect shift under optional stopping and route to fast/backup/human tiers | `online_conformal_pvalue`, `BettingCUSUM`, `GuardBandDeferral`, `ConformalCascadeGate`, `welch_satterthwaite_df` | `confloop.cascade` | [Operators](operators.md#4-shift-detection-and-deferral-confloopcascade) |
| Integrate lazily with `pyribs`, `BoTorch`, `scikit-learn`, or `PyTorch` | `ConformalRibsSelector`, `BoTorchConformalSelector`, `ConformalSklearnRegressor`, `torch_ensemble_guard` | `confloop.adapters` | [Architecture](architecture.md#optional-adapters-and-isolation) |
| Evaluate coverage, interval sharpness, subgroup parity, FDR/FCR, AURC, or block bootstrap CIs | Metric functions & anti-leakage contracts | `confloop.metrics`, `confloop.contracts` | [Metrics & Contracts](metrics-and-contracts.md) |

## Documentation Map

- [**Architecture**](architecture.md) — Package layout, pure `NumPy`/`SciPy` boundary, module dependency graph, immutability, serialization, lazy optional adapters, and anti-leakage design.
- [**Operators Guide**](operators.md) — Mathematical definitions, configuration options, and runnable examples for all four operator modules.
- [**Validity Boundaries**](validity.md) — Exact vs. PAC vs. anytime-valid vs. asymptotic guarantees, required assumptions, negative controls, and JCGM 101/106 rules.
- [**Metrics & Anti-Leakage Contracts**](metrics-and-contracts.md) — Diagnostic metrics and runtime guards for unit isolation, causal timestamps, guarded labels, and RNG streams.
- [**API Reference**](api-reference.md) — Full listing of public classes, dataclasses, functions, parameters, return types, and exceptions.
- [**Contributing**](../CONTRIBUTING.md) — Local environment setup, quality checks, core LOC budget, and optional adapter testing.
