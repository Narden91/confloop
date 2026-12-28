# API Reference

## Top-Level Package (`confloop`)

```python
from confloop import (
    BatchConformalSelector,
    CalSelectPlus,
    ConformalCascadeGate,
    DelayBlockTracker,
    GuardBandDeferral,
    MondrianHorizonCalibrator,
    __version__,
    bh_select,
    pac_beta_binomial_quantile,
    uniform_thin,
    weighted_conformal_quantile,
)
```

---

## `confloop.selection`

### `lexicographic_pvalues`
```python
lexicographic_pvalues(
    scores_cal: ArrayLike,
    scores_test: ArrayLike,
    rng: np.random.Generator | int | None = None,
    *,
    tie_keys_cal: ArrayLike | None = None,
    tie_keys_test: ArrayLike | None = None,
) -> NDArray[np.float64]
```
Computes exact split-conformal p-values with independent uniform lexicographic tie-breaking. Raises `ValueError` on non-1D, empty `scores_cal`, non-finite values, mismatched tie-key lengths, or duplicate tie keys; raises `LeakageError` if any input holds `GuardedLabels`.

### `bh_select`
```python
bh_select(pvalues: ArrayLike, q: float) -> NDArray[np.intp]
```
Runs step-up Benjamini–Hochberg selection at level `q in (0, 1]` and returns sorted 0-based indices.

### `uniform_thin`
```python
uniform_thin(
    discovery_idx: ArrayLike,
    capacity: int,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.intp]
```
Retains up to `capacity` indices from `discovery_idx` uniformly without replacement (`C-thin`) and returns sorted indices.

### `BatchSplit` (frozen dataclass)
Fields: `cal_index`, `test_index`, `tie_keys`, `pool_size`, `unit_ids`.

### `SelectionResult` (frozen dataclass)
Fields: `pvalues`, `discovery_index`, `selected_index`, `rank_selected_index`, `cal_index`, `test_index`, `capacity`, `strategy`.

### `BatchConformalSelector`
- `__init__(q: float = 0.2, cal_fraction: float = 0.5, rng: np.random.Generator | int | None = None)`
- `split_batch(n_pool: int, *, cal_size: int | None = None, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False) -> BatchSplit`
- `select_after_cal(split: BatchSplit, *, cal_labels: ArrayLike, pred_means: ArrayLike, pred_scales: ArrayLike, threshold: float, capacity: int | None = None, strategy: Literal["thin", "rank", "full"] = "thin", minimize: bool = True) -> SelectionResult`

---

## `confloop.mondrian`

### `pac_beta_binomial_quantile`
```python
pac_beta_binomial_quantile(scores: ArrayLike, alpha: float, delta: float) -> float
```
Returns the smallest order statistic of `scores` certifying training-conditional coverage `>= 1 - alpha` with probability `>= 1 - delta`, or `math.inf` if `scores.size` is insufficient.

### `MondrianTable` (frozen dataclass)
Fields: `horizon`, `alpha`, `delta`, `num_strata`, `bin_edges`, `scales`, `stratum_counts`, `spread_floor`, `u_max`, `u1_scale`, `u2_scale`, `cal_scores`.
- `stratum_index(pred_returns: ArrayLike) -> NDArray[np.intp]`
- `scale(pred_returns: ArrayLike, raw_spreads: ArrayLike) -> NDArray[np.float64]`
- `to_dict() -> dict[str, Any]`
- `MondrianTable.from_dict(data: Mapping[str, Any]) -> MondrianTable`

### `MondrianHorizonCalibrator`
- `__init__(n_strata: int = 4, alpha: float = 0.10, delta: float | None = 0.10, min_stratum_size: int = 40, *, fallback_strata: int = 3, floor_quantile: float = 0.05, u_max_quantile: float = 0.95)`
- Properties: `horizons -> tuple[int, ...]`, attribute `fitted_unit_ids_: dict[int, frozenset[Hashable]]`
- `get_table(horizon: int) -> MondrianTable`
- `fit_uncertainty_scales(u1_cal: ArrayLike, u2_cal: ArrayLike, *, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False) -> tuple[float, float]`
- `combine_uncertainty(u1: ArrayLike, u2: ArrayLike, *, horizon: int | None = None, scales: tuple[float, float] | None = None) -> NDArray[np.float64]`
- `fit_horizon(horizon: int, pred_returns: ArrayLike, target_returns: ArrayLike, raw_spreads: ArrayLike | None = None, *, u1=None, u2=None, unit_ids=None, val_pred_returns=None, val_raw_spreads=None, val_u1=None, val_u2=None, val_unit_ids=None, allow_duplicate_units: bool = False, use_pac: bool | None = None, spread_floor: float | None = None, bin_edges: ArrayLike | None = None) -> MondrianTable`
- `scale(horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids=None, allow_overlapping_units: bool = False) -> NDArray[np.float64]`
- `predict_interval(horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids=None, allow_overlapping_units: bool = False) -> tuple[NDArray[np.float64], NDArray[np.float64]]`
- `stratum_coverage(horizon: int, pred_returns: ArrayLike, target_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids=None, allow_overlapping_units: bool = False) -> dict[int, float]`

---

## `confloop.tracking`

### `weighted_conformal_quantile`
```python
weighted_conformal_quantile(
    scores: ArrayLike,
    weights: ArrayLike,
    alpha: float,
    *,
    test_weight: ArrayLike | float | None = None,
    cap_at_max: bool = False,
) -> NDArray[np.float64] | float
```
Computes the exact weighted split-conformal quantile for 1D weights `(n,)` or batched query weights `(T, n)`.

### `DelayBlockTracker`
- `__init__(alpha: float = 0.10, period: int = 24, coarse_groups: int = 5, *, granularity: str = "auto", eta_blk: float = 0.30, normalize_by_delay: bool = True, scale_shrinkage: float = 2.0, scale_floor: float = 2e-3, gamma_floor: float = 1e-3)`
- `fit_scale(fit_residuals: ArrayLike, fit_phases: ArrayLike, *, fit_wkday_phases=None, fit_timestamps=None) -> DelayBlockTracker`
- `calibrate(cal_residuals: ArrayLike, cal_phases: ArrayLike, *, cal_wkday_phases=None, cal_timestamps=None, alpha: float | None = None) -> DelayBlockTracker`
- `track(test_scores: ArrayLike, test_phases: ArrayLike, origins: ArrayLike, horizon: int, *, test_wkday_phases=None, eta_blk: float | None = None, normalize_by_delay: bool | None = None) -> tuple[NDArray[np.float64], dict[str, Any]]`
- `reset_online(*, dt_min: float | None = None) -> None`
- `step(timestamp: float | int, phase: int, *, wkday_phase: int | None = None) -> NDArray[np.float64] | float`
- `update(origin_timestamp: float | int, observed_score: ArrayLike | float, *, horizon: int, current_timestamp: float | int | None = None) -> None`

### `CalSelectPlus`
- `__init__(alpha: float = 0.10, period: int = 24, coarse_groups: int = 5)`
- `fit(full_residuals: ArrayLike, full_phases: ArrayLike, *, full_wkday_phases=None, timestamps=None, conditioning_indices=None, paired_indices=None) -> CalSelectPlus`
- `half_widths(test_phases: ArrayLike, *, test_wkday_phases=None) -> NDArray[np.float64]`
- Fitted attributes: `selected_granularity_`, `selected_pooling_`, `selected_method_`, `validation_scores_`.

### `MatchedClockControls`
- `__init__(alpha: float = 0.10, period: int = 24, coarse_groups: int = 5, mode: str = "T")` (`mode` in `{"coarse", "T", "week_phase_2T"}`)
- `fit(residuals: ArrayLike, phases: ArrayLike, *, wkday_phases=None, timestamps=None) -> MatchedClockControls`
- `half_widths(phases: ArrayLike, *, wkday_phases=None) -> NDArray[np.float64]`
- `MatchedClockControls.fit_all(residuals, phases, *, alpha=0.10, period=24, coarse_groups=5, wkday_phases=None, timestamps=None) -> dict[str, MatchedClockControls]`

---

## `confloop.cascade`

### `BettingCUSUM`
- `__init__(alpha: float = 0.05, *, kappa: float = 0.5, bet_fraction: float = 1.0, p_floor: float = 1e-4)`
- `reset() -> None`
- `update(p_value: float) -> bool`
- Properties: `wealth`, `threshold`, `alarm`, `steps`.

### `GuardDecision` (frozen dataclass)
Fields: `decision` (`"accept" | "reject" | "defer"`), `lower`, `upper`, `u_ai`, `u_ref`, `tur`, `straddles_low`, `straddles_high`.

### `GuardBandDeferral`
- `__init__(tolerance_low: float, tolerance_high: float, *, u_ref: float = 0.0, propagate_u_ref: bool = False, ref_coverage_factor: float = 1.96, min_tur: float | None = None)`
- `decide(lower: float, upper: float, *, u_ai: float | None = None) -> GuardDecision`
- `decide_from_samples(ensemble_preds: ArrayLike, q_cal: float, *, mean_pred: float | None = None) -> GuardDecision`
- `decide_set(prediction_set: Sequence[Any]) -> Literal["accept", "reject", "defer"]`

### `CascadeDecision` (frozen dataclass)
Fields: `tier` (`"fast" | "backup" | "slow"`), `reason`, `cusum_wealth`, `cusum_alarm`, `guard_decision`, `tur`.

### `ConformalCascadeGate`
- `__init__(cusum: BettingCUSUM | None = None, guard_band: GuardBandDeferral | None = None, *, confirm_windows: int = 1, tau_oos: float | None = None, allow_backup: bool = True)`
- `reset() -> None`
- `route(*, p_value=None, residual=None, threshold=None, interval=None, backup_uncertainty=None, u_ai=None) -> CascadeDecision`

---

## `confloop.metrics`

- `beta_binomial_coverage_check(covered: ArrayLike, n_cal: int, alpha: float, *, delta: float = 0.05) -> dict[str, float | bool]`
- `winkler_score(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> NDArray[np.float64]`
- `fdp_fcr(selected: ArrayLike, true_good: ArrayLike, lower: ArrayLike | None = None, upper: ArrayLike | None = None, y_true: ArrayLike | None = None) -> dict[str, float]`
- `aurc(risks: ArrayLike, scores: ArrayLike, *, higher_is_uncertain: bool = True) -> float`
- `moving_block_bootstrap_ci(x: ArrayLike, block_len: int = 24, n_boot: int = 2000, rng: np.random.Generator | int | None = None, *, alpha: float = 0.05) -> tuple[float, float, float]`
- `holm_bonferroni(pvalues: ArrayLike) -> NDArray[np.float64]`

---

## Exceptions

- `ValueError`: Invalid probability ranges, shape mismatches, non-finite inputs, duplicate/overlapping `unit_ids`, non-monotonic timestamps, or unstepped online origins.
- `TypeError`: Passing `str`/`bytes` for `unit_ids` or `prediction_set`, or non-integer discovery indices.
- `RuntimeError`: Calling prediction/tracking methods before `fit_scale()`/`calibrate()` or `fit_uncertainty_scales()`.
- `LeakageError(RuntimeError)`: Passing `GuardedLabels` into any non-metric operator, overlapping `fit_timestamps` with `cal_timestamps`, or applying unresolved future feedback (`origin_timestamp + horizon > current_timestamp`).
