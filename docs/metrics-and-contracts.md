# Evaluation Metrics and Anti-Leakage Contracts

`confloop` separates read-only evaluation from calibration and decision state. This page documents the diagnostic functions in `confloop.metrics` and the four anti-leakage rules enforced across the library.

---

## Diagnostic Metrics (`confloop.metrics`)

All functions in `confloop.metrics` accept plain `ArrayLike` inputs or `GuardedLabels` wrappers without modifying caller buffers.

| Function | Purpose | Key Output |
| :--- | :--- | :--- |
| `beta_binomial_coverage_check(covered, n_cal, alpha, *, delta=0.05)` | Tests empirical coverage against the exact split-conformal Beta-Binomial law `BetaBinom(n_test, k, n_cal + 1 - k)`. | Dict with `empirical_coverage`, `expected_coverage`, `theoretical_std`, `beta_lower`, `beta_upper`, `within_band`, `p_value`. |
| `winkler_score(y_true, lower, upper, alpha)` | Proper interval scoring rule combining width and miss penalty `(2 / alpha) * distance`. | 1D/ND `float64` array of per-sample scores. |
| `fdp_fcr(selected, true_good, lower=None, upper=None, y_true=None)` | Computes False Discovery Proportion (FDP) and optional False Coverage-statement Rate (FCR) on selected indices or boolean masks. | Dict with `fdp`, `fcr` (`nan` if intervals omitted), `n_selected`. |
| `aurc(risks, scores, *, higher_is_uncertain=True)` | Tie-averaged Area Under the Risk-Coverage curve for selective prediction. | Scalar `float` in `[min(risks), max(risks)]`. |
| `moving_block_bootstrap_ci(x, block_len=24, n_boot=2000, rng=None, *, alpha=0.05)` | Künsch moving-block bootstrap confidence interval for autocorrelated series. | Tuple `(mean, ci_low, ci_high)`. |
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
    winkler_score,
)

rng = np.random.default_rng(17)
n = 250
y_hat = rng.normal(size=n)
spread = rng.uniform(0.5, 1.5, size=n)
y_true = y_hat + spread * rng.normal(size=n)
lo, hi = y_hat - 1.65 * spread, y_hat + 1.65 * spread
covered = (y_true >= lo) & (y_true <= hi)

bb = beta_binomial_coverage_check(covered, n_cal=250, alpha=0.10)
ws = winkler_score(y_true, lo, hi, alpha=0.10)
w_mean, w_lo, w_hi = moving_block_bootstrap_ci(ws, block_len=16, n_boot=500, rng=rng)
sel_stats = fdp_fcr(selected=[0, 2, 5, 8], true_good=(y_true < 0.5), lower=lo, upper=hi, y_true=y_true)
area = aurc(risks=(~covered).astype(float), scores=hi - lo)
adj = holm_bonferroni([0.005, 0.03, 0.12])

print(
    f"within_band={bb['within_band']}, winkler={w_mean:.2f} [{w_lo:.2f}, {w_hi:.2f}], "
    f"fdp={sel_stats['fdp']:.2f}, fcr={sel_stats['fcr']:.2f}, aurc={area:.4f}, adj={adj.round(3).tolist()}"
)
```

---

## Anti-Leakage Engineering Contracts

Closed-loop experiments are vulnerable to subtle leakage between training, calibration, selection, and evaluation. `confloop` checks four invariants at runtime:

### 1. Disjoint Unit / Episode IDs
- `BatchConformalSelector.split_batch(..., unit_ids=...)` tracks seen unit IDs across rounds and raises `ValueError` on duplicate or previously seen IDs unless `allow_duplicate_units=True`.
- `MondrianHorizonCalibrator.fit_horizon`, `scale`, `predict_interval`, and `stratum_coverage` raise `ValueError` if unit IDs duplicate within a split or overlap between calibration, validation, and test splits (unless explicitly overridden).

### 2. Chronological & No-Lookahead Timestamps
- `DelayBlockTracker.fit_scale`, `calibrate`, `track`, `CalSelectPlus.fit`, and `MatchedClockControls.fit` verify strictly increasing timestamps when `timestamps` are provided.
- `DelayBlockTracker.calibrate` raises `LeakageError` (subclass of `RuntimeError`) if `fit_timestamps[-1] >= cal_timestamps[0]`.
- `DelayBlockTracker.update` raises `LeakageError` if `origin_timestamp > current_timestamp` or `origin_timestamp + horizon > current_timestamp`.
- `CalSelectPlus.fit` raises `LeakageError` if explicit `conditioning_indices` do not strictly precede `paired_indices`.

### 3. Diagnostic Label Isolation (`GuardedLabels`)
- Wrapping held-out oracle arrays in `GuardedLabels` blocks NumPy conversion, indexing, iteration, and scalar casts with `LeakageError`.
- Every calibrator, selector, tracker, and router calls `reject_guarded(...)` on its inputs so held-out evaluation arrays cannot enter fitting or control state.
- Read-only functions in `confloop.metrics` unwrap `GuardedLabels` cleanly via `reveal_for_metrics()` without mutating the underlying read-only buffer.

### 4. Isolated RNG Streams (`IsolatedRNGStreams`)
- `IsolatedRNGStreams.from_seed(seed)` spawns three independent `PCG64` generators (`optimizer`, `calibrator`, `diagnostics`) from `np.random.SeedSequence(seed).spawn(3)`.
- Drawing bootstrap resamples on `streams.diagnostics` never shifts random numbers consumed by `streams.optimizer` or `streams.calibrator`.

### Contract Enforcement Example

```python
import numpy as np
from confloop import BatchConformalSelector, DelayBlockTracker
from confloop._contracts import GuardedLabels, IsolatedRNGStreams, LeakageError
from confloop.metrics import winkler_score

# 1. Isolated RNG streams keep control unaffected by diagnostic bootstrap draws
s1 = IsolatedRNGStreams.from_seed(99)
s2 = IsolatedRNGStreams.from_seed(99)
_ = s2.diagnostics.normal(size=10_000)  # Extra diagnostic work
assert np.array_equal(s1.calibrator.random(5), s2.calibrator.random(5))

# 2. GuardedLabels are rejected by operators but accepted by read-only metrics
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

# 3. Lookahead delayed feedback raises LeakageError
res = np.abs(s1.optimizer.normal(size=120))
ph = np.arange(120) % 12
ts = np.arange(120, dtype=np.float64)
trk = DelayBlockTracker(alpha=0.10, period=12)
trk.fit_scale(res[:60], ph[:60], fit_timestamps=ts[:60])
trk.calibrate(res[60:90], ph[60:90], cal_timestamps=ts[60:90])
trk.step(timestamp=100.0, phase=4)
try:
    trk.update(origin_timestamp=100.0, observed_score=0.5, horizon=6, current_timestamp=100.0)
    raise AssertionError("Expected LeakageError")
except LeakageError:
    pass

print("All anti-leakage checks verified.")
```
