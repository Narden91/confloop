# Evaluation Metrics and Anti-Leakage Contracts

`confloop` separates read-only evaluation from calibration and decision state. This page documents the diagnostic functions in `confloop.metrics` and the four anti-leakage rules enforced across the library.

---

## Diagnostic Metrics (`confloop.metrics`)

All functions in `confloop.metrics` accept plain `ArrayLike` inputs or `GuardedLabels` wrappers without modifying caller buffers.

| Function | Purpose | Key Output |
| :--- | :--- | :--- |
| `beta_binomial_coverage_check(covered, n_cal, alpha, *, delta=0.05)` | Tests empirical coverage against the exact split-conformal Beta-Binomial law `BetaBinom(n_test, k, n_cal + 1 - k)`. | Dict with `empirical_coverage`, `expected_coverage`, `theoretical_std`, `beta_lower`, `beta_upper`, `within_band`, `p_value`. |
| `winkler_score(y_true, lower, upper, alpha)` | Proper interval scoring rule combining width and miss penalty `(2 / alpha) * distance`. | 1D/ND `float64` array of per-sample scores. |
| `pinball_loss(y_true, y_pred, tau)` | Proper quantile check loss at level `tau in (0, 1)`. | 1D/ND `float64` array of per-sample quantile losses. |
| `fdp_fcr(selected, true_good, lower=None, upper=None, y_true=None)` | Computes False Discovery Proportion (FDP) and optional False Coverage-statement Rate (FCR) on unique integer indices or boolean masks (`lower`, `upper`, `y_true` must all be provided or all omitted). | Dict with `fdp`, `fcr` (`nan` if intervals omitted), `n_selected`. |
| `worst_group_coverage(covered, groups, *, min_group_size=1)` | Computes worst-group empirical coverage across finite subgroups meeting `min_group_size`. | Dict with `worst_coverage`, `worst_group`, `worst_group_size`, `overall_coverage`, `group_coverages`, `group_counts`, `n_groups`, `n_dropped_groups`. |
| `aurc(risks, scores, *, higher_is_uncertain=True)` | Tie-averaged Area Under the Risk-Coverage curve for selective prediction. | Scalar `float` in `[min(risks), max(risks)]`. |
| `moving_block_bootstrap_ci(x, block_len=24, n_boot=2000, rng=None, *, alpha=0.05, circular=False)` | Künsch moving-block (or Politis–Romano circular when `circular=True`) bootstrap confidence interval for autocorrelated series. | Tuple `(mean, ci_low, ci_high)`. |
| `holm_bonferroni(pvalues)` | Step-down Holm–Bonferroni multiple-testing adjusted p-values in original input order. | 1D `float64` array in `[0, 1]`. |

### Metrics Example

```python
import numpy as np
from confloop.metrics import (
    aurc,
    beta_binomial_coverage_check,
    fdp_fcr,
    holm_bonferroni,
    moving_block_bootstrap_ci,
    pinball_loss,
    winkler_score,
    worst_group_coverage,
)

rng = np.random.default_rng(17)
n = 250
y_hat = rng.normal(size=n)
spread = rng.uniform(0.5, 1.5, size=n)
y_true = y_hat + spread * rng.normal(size=n)
lo, hi = y_hat - 1.65 * spread, y_hat + 1.65 * spread
covered = (y_true >= lo) & (y_true <= hi)
groups = np.where(y_hat >= 0.0, "high", "low")

bb = beta_binomial_coverage_check(covered, n_cal=250, alpha=0.10)
ws = winkler_score(y_true, lo, hi, alpha=0.10)
pb = pinball_loss(y_true, hi, tau=0.95)
wg = worst_group_coverage(covered, groups, min_group_size=20)
w_mean, w_lo, w_hi = moving_block_bootstrap_ci(ws, block_len=16, n_boot=500, rng=rng, circular=True)
sel_stats = fdp_fcr(selected=[0, 2, 5, 8], true_good=(y_true < 0.5), lower=lo, upper=hi, y_true=y_true)
area = aurc(risks=(~covered).astype(float), scores=hi - lo)
adj = holm_bonferroni([0.005, 0.03, 0.12])

print(
    f"within_band={bb['within_band']}, worst_grp={wg['worst_coverage']:.3f}, "
    f"winkler={w_mean:.2f} [{w_lo:.2f}, {w_hi:.2f}], pinball={pb.mean():.3f}, "
    f"fdp={sel_stats['fdp']:.2f}, fcr={sel_stats['fcr']:.2f}, aurc={area:.4f}, adj={adj.round(3).tolist()}"
)
```

---

## Anti-Leakage Engineering Contracts (`confloop.contracts`)

Closed-loop experiments are vulnerable to subtle leakage between training, calibration, selection, and evaluation. Public contract helpers (`GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`, `check_chronological_timestamps`, `check_disjoint_units`, `reject_guarded`) are exported from `confloop.contracts` (with `GuardedLabels`, `IsolatedRNGStreams`, and `LeakageError` also exported at top-level `confloop`). `confloop` checks four invariants at runtime:

### 1. Disjoint Unit / Episode IDs
- `BatchConformalSelector.split_batch(..., unit_ids=...)` tracks seen unit IDs across rounds (read via `seen_units` and clearable with `reset_seen_units()`) and raises `ValueError` on duplicate or previously seen IDs unless `allow_duplicate_units=True`.
- `MondrianHorizonCalibrator.fit_horizon`, `scale`, `predict_interval`, and `stratum_coverage` raise `ValueError` if unit IDs duplicate within a split or overlap between calibration, validation, and test splits (unless explicitly overridden). `ConformalSklearnRegressor.fit` splits by unique unit groups when `allow_duplicate_units=True` and uses a 3-way split (`train / spread_val / cal`) when `fit_spread_estimator=True` so repeated observations of one unit never cross splits and spread models never fit in-sample residuals.

### 2. Chronological & No-Lookahead Timestamps
- `DelayBlockTracker.fit_scale`, `calibrate`, `track`, `CalSelectPlus.fit`, and `MatchedClockControls.fit` verify strictly increasing timestamps when `timestamps` are provided. For `np.datetime64` inputs, `confloop` compares exact `int64` nanoseconds (`datetime64[ns]`), rejecting `NaT` and preserving `1 ns` resolution at 2026+ epochs without `float64` precision loss.
- `DelayBlockTracker.calibrate` raises `LeakageError` (subclass of `RuntimeError`) if `fit_timestamps[-1] >= cal_timestamps[0]`.
- `DelayBlockTracker.update` raises `LeakageError` if `origin_timestamp > current_timestamp` or `origin_timestamp + horizon > current_timestamp` (checked for both the passed origin and any matched tolerance-queue origin).
- `CalSelectPlus.fit` raises `LeakageError` if explicit `conditioning_indices` do not strictly precede `paired_indices`.

### 3. Diagnostic Label Isolation (`GuardedLabels`)
- Wrapping held-out oracle arrays in `GuardedLabels` blocks NumPy conversion, indexing, iteration, and scalar casts with `LeakageError`.
- Every calibrator, selector, tracker, and router calls `reject_guarded(...)` recursively across nested mappings, sequences, tuples/sets, dataclasses, and object-dtype `ndarray`s (with cycle protection) so held-out evaluation arrays cannot enter fitting or control state.
- Read-only functions in `confloop.metrics` unwrap `GuardedLabels` cleanly via `reveal_for_metrics()` without mutating the underlying read-only buffer.

### 4. Isolated RNG Streams (`IsolatedRNGStreams`)
- `IsolatedRNGStreams.from_seed(seed)` validates that `seed` is a non-boolean non-negative integer and spawns three independent `PCG64` generators (`optimizer`, `calibrator`, `diagnostics`) from `np.random.SeedSequence(seed).spawn(3)`.
- Drawing bootstrap resamples on `streams.diagnostics` never shifts random numbers consumed by `streams.optimizer` or `streams.calibrator`.

### Contract Enforcement Example

```python
import numpy as np
from confloop import (
    BatchConformalSelector,
    DelayBlockTracker,
    GuardedLabels,
    IsolatedRNGStreams,
    LeakageError,
)
from confloop.metrics import winkler_score

# 1. Isolated RNG streams keep control unaffected by diagnostic bootstrap draws
s1 = IsolatedRNGStreams.from_seed(99)
s2 = IsolatedRNGStreams.from_seed(99)
_ = s2.diagnostics.normal(size=10_000)  # Extra diagnostic work
assert np.array_equal(s1.calibrator.random(5), s2.calibrator.random(5))

# 2. GuardedLabels are rejected (even inside nested containers) by operators, accepted by metrics
held_out = GuardedLabels(np.array([0.2, -0.1, 0.5]), tag="test_oracle")
scores = winkler_score(held_out, np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]), alpha=0.10)
assert scores.shape == (3,)

sel = BatchConformalSelector(q=0.2, rng=s1.calibrator)
split = sel.split_batch(n_pool=6, cal_size=3)
try:
    sel.select_after_cal(
        split,
        cal_labels=held_out,  # Blocked!
        pred_means=np.zeros(6),
        pred_scales=np.ones(6),
        threshold=0.0,
    )
    raise AssertionError("Expected LeakageError")
except LeakageError:
    pass

# 3. Lookahead delayed feedback raises LeakageError (even on 1-ns datetime64[ns] timestamps)
res = np.abs(s1.optimizer.normal(size=120))
ph = np.arange(120) % 12
ts = np.datetime64("2026-08-01T00:00:00", "ns") + np.arange(120, dtype="timedelta64[ns]")
trk = DelayBlockTracker(alpha=0.10, period=12)
trk.fit_scale(res[:60], ph[:60], fit_timestamps=ts[:60])
trk.calibrate(res[60:90], ph[60:90], cal_timestamps=ts[60:90])
trk.step(timestamp=ts[100], phase=4)
try:
    trk.update(
        origin_timestamp=ts[100],
        observed_score=0.5,
        horizon=np.timedelta64(6, "ns"),
        current_timestamp=ts[100],
    )
    raise AssertionError("Expected LeakageError")
except LeakageError:
    pass

print("All anti-leakage checks verified.")
```
