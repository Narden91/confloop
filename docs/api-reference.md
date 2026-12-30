# API Reference

## Top-Level Package (`confloop`)

```python
from confloop import (
    BatchConformalSelector,
    BettingCUSUM,
    CalSelectPlus,
    ConformalCascadeGate,
    DelayBlockTracker,
    GuardBandDeferral,
    GuardedLabels,
    IsolatedRNGStreams,
    LeakageError,
    MatchedClockControls,
    MondrianHorizonCalibrator,
    __version__,
    bh_fcr_intervals,
    bh_select,
    online_conformal_pvalue,
    pac_beta_binomial_quantile,
    uniform_thin,
    weighted_conformal_quantile,
    weighted_lexicographic_pvalues,
)
```

---

## `confloop.contracts`

Public anti-leakage, timestamp, unit-ID, and RNG stream contracts:

- `LeakageError(RuntimeError)`
- `GuardedLabels(data: ArrayLike, *, tag: str = "diagnostic")` — read-only wrapper blocked outside `confloop.metrics` (`reveal_for_metrics()`).
- `IsolatedRNGStreams.from_seed(seed: int) -> IsolatedRNGStreams` — independent `optimizer`, `calibrator`, `diagnostics` `PCG64` streams.
- `reject_guarded(*values: Any, context: str = "") -> None` — recursive cycle-safe check across mappings, tuples/lists/sets, dataclasses, object arrays, and sequences.
- `check_chronological_timestamps(timestamps: ArrayLike, *, strictly_increasing: bool = True, name: str = "timestamps") -> NDArray[np.float64]` — supports numeric and `np.datetime64[ns]` (`1 ns` exact `int64` checks, rejecting `NaT`).
- `check_disjoint_units(unit_ids: Sequence[Hashable], *, seen_units: AbstractSet[Hashable] | None = None, allow_duplicates: bool = False, context: str = "calibration") -> tuple[tuple[Hashable, ...], frozenset[Hashable]]`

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
Computes exact split-conformal p-values with vectorized $O((m+n)\log(m+n))$ lexicographic tie-breaking.

### `weighted_lexicographic_pvalues`
```python
weighted_lexicographic_pvalues(
    scores_cal: ArrayLike,
    scores_test: ArrayLike,
    weights_cal: ArrayLike,
    weights_test: ArrayLike,
    rng: np.random.Generator | int | None = None,
    *,
    tie_keys_cal: ArrayLike | None = None,
    tie_keys_test: ArrayLike | None = None,
) -> NDArray[np.float64]
```
Computes weighted split-conformal p-values under non-negative weights (`sum(weights_cal) > 0`).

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

### `bh_fcr_intervals`
```python
bh_fcr_intervals(
    cal_residuals: ArrayLike,
    pred_means: ArrayLike,
    pred_scales: ArrayLike,
    selected_index: ArrayLike,
    n_test: int,
    q: float,
    *,
    dependence: Literal["by_harmonic", "independent_simple"] = "by_harmonic",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```
Constructs Benjamini–Yekutieli FCR-adjusted split-conformal `(lower, upper)` intervals aligned to `selected_index` using `"by_harmonic"` (divides `q` by `H_{n_test}`, default) or `"independent_simple"` (`q * |S| / n_test`).

### `BatchSplit` & `SelectionResult` (frozen dataclasses)
- `BatchSplit`: `cal_index`, `test_index`, `tie_keys`, `pool_size`, `unit_ids`.
- `SelectionResult`: `pvalues`, `discovery_index`, `selected_index`, `rank_selected_index`, `cal_index`, `test_index`, `capacity`, `strategy`.

### `BatchConformalSelector`
- `__init__(q: float = 0.2, cal_fraction: float = 0.5, rng: np.random.Generator | int | None = None)`
- Property `seen_units -> frozenset[Hashable]` and `reset_seen_units() -> None`
- `split_batch(n_pool: int, *, cal_size: int | None = None, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False) -> BatchSplit`
- `select_after_cal(split: BatchSplit, *, cal_labels: ArrayLike, pred_means: ArrayLike, pred_scales: ArrayLike, threshold: float, capacity: int | None = None, strategy: Literal["thin", "rank", "full"] = "thin", minimize: bool = True) -> SelectionResult`

---

## `confloop.mondrian`

### `pac_beta_binomial_quantile`
```python
pac_beta_binomial_quantile(scores: ArrayLike, alpha: float, delta: float) -> float
```
Uses $O(\log m)$ `betainc` binary search to return the smallest order statistic certifying training-conditional coverage `>= 1 - alpha` with probability `>= 1 - delta`, or `math.inf` if `scores.size` is insufficient.

### `MondrianTable` (frozen dataclass)
Fields: `horizon`, `alpha`, `delta`, `num_strata`, `bin_edges`, `scales`, `stratum_counts`, `spread_floor`, `u_max`, `u1_scale`, `u2_scale`, `cal_scores`, `asymmetric`, `scales_lower`, `scales_upper`.
- `stratum_index(pred_returns: ArrayLike) -> NDArray[np.intp]`
- `scale_bounds(pred_returns: ArrayLike, raw_spreads: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]`
- `scale(pred_returns: ArrayLike, raw_spreads: ArrayLike) -> NDArray[np.float64]`
- `to_dict() -> dict[str, Any]` (`schema_version=1`)
- `MondrianTable.from_dict(data: Mapping[str, Any]) -> MondrianTable`

### `MondrianHorizonCalibrator`
- `__init__(n_strata: int = 4, alpha: float = 0.10, delta: float | None = 0.10, min_stratum_size: int = 40, *, fallback_strata: int = 3, floor_quantile: float = 0.05, u_max_quantile: float = 0.95)`
- Properties: `horizons -> tuple[int, ...]`, attribute `fitted_unit_ids_: dict[int, frozenset[Hashable]]`
- `get_table(horizon: int) -> MondrianTable`
- `fit_uncertainty_scales(u1_cal: ArrayLike, u2_cal: ArrayLike, *, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False) -> tuple[float, float]`
- `combine_uncertainty(u1: ArrayLike, u2: ArrayLike, *, horizon: int | None = None, scales: tuple[float, float] | None = None) -> NDArray[np.float64]`
- `fit_horizon(horizon: int, pred_returns: ArrayLike, target_returns: ArrayLike, raw_spreads: ArrayLike | None = None, *, u1=None, u2=None, unit_ids=None, val_pred_returns=None, val_raw_spreads=None, val_u1=None, val_u2=None, val_unit_ids=None, allow_duplicate_units: bool = False, use_pac: bool | None = None, spread_floor: float | None = None, bin_edges: ArrayLike | None = None, signed_residuals: bool = False) -> MondrianTable` (requires `alpha < 0.5` when `signed_residuals=True`; emits `UserWarning` if auxiliary parameters are fitted on `D_cal` when `val_*` splits are omitted)
- `scale(horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids=None, allow_overlapping_units: bool = False) -> NDArray[np.float64]`
- `predict_interval(horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids=None, allow_overlapping_units: bool = False) -> tuple[NDArray[np.float64], NDArray[np.float64]]`
- `stratum_coverage(horizon: int, pred_returns: ArrayLike, target_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids=None, allow_overlapping_units: bool = False) -> dict[int, float]`
- `to_dict(*, include_unit_ids: bool = False) -> dict[str, Any]` and `MondrianHorizonCalibrator.from_dict(data: Mapping[str, Any]) -> MondrianHorizonCalibrator`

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
Computes the exact weighted split-conformal quantile for 1D weights `(n,)` or batched query weights `(T, n)` (`test_weight=None` defaults to `1.0`, Barber et al., 2023).

### `DelayBlockTracker`
- `__init__(alpha: float = 0.10, period: int = 24, coarse_groups: int = 5, *, granularity: str = "auto", eta_blk: float = 0.30, normalize_by_delay: bool = True, scale_shrinkage: float = 2.0, scale_floor: float = 2e-3, gamma_floor: float = 1e-3, max_pending: int | None = None, timestamp_tol: float = 0.0)`
- `fit_scale(fit_residuals: ArrayLike, fit_phases: ArrayLike, *, fit_wkday_phases=None, fit_timestamps=None) -> DelayBlockTracker`
- `calibrate(cal_residuals: ArrayLike, cal_phases: ArrayLike, *, cal_wkday_phases=None, cal_timestamps=None, alpha: float | None = None) -> DelayBlockTracker`
- `track(test_scores: ArrayLike, test_phases: ArrayLike, origins: ArrayLike, horizon: int | np.timedelta64, *, test_wkday_phases=None, eta_blk: float | None = None, normalize_by_delay: bool | None = None) -> tuple[NDArray[np.float64], dict[str, Any]]`
- `reset_online(*, dt_min: float | int | np.timedelta64 | None = None) -> None`
- `expire_before(cutoff_timestamp: float | int | np.datetime64) -> int`
- `step(timestamp: float | int | np.datetime64, phase: int, *, wkday_phase: int | None = None) -> NDArray[np.float64] | float`
- `update(origin_timestamp: float | int | np.datetime64, observed_score: ArrayLike | float, *, horizon: int | np.timedelta64, current_timestamp: float | int | np.datetime64 | None = None) -> None`
- Diagnostics: `dropped_pending_count_`, `last_diagnostics_["dropped_pending_count"]`.

### `CalSelectPlus`
- `__init__(alpha: float = 0.10, period: int = 24, coarse_groups: int = 5)`
- `fit(full_residuals: ArrayLike, full_phases: ArrayLike, *, full_wkday_phases=None, timestamps=None, conditioning_indices=None, paired_indices=None, n_folds: int = 1) -> CalSelectPlus`
- `half_widths(test_phases: ArrayLike, *, test_wkday_phases=None) -> NDArray[np.float64]`

### `MatchedClockControls`
- `__init__(alpha: float = 0.10, period: int = 24, coarse_groups: int = 5, mode: str = "T")`
- `fit(residuals: ArrayLike, phases: ArrayLike, *, wkday_phases=None, timestamps=None) -> MatchedClockControls`
- `half_widths(phases: ArrayLike, *, wkday_phases=None) -> NDArray[np.float64]`
- `MatchedClockControls.fit_all(residuals, phases, *, alpha=0.10, period=24, coarse_groups=5, wkday_phases=None, timestamps=None) -> dict[str, MatchedClockControls]`

---

## `confloop.cascade`

### `online_conformal_pvalue`
```python
online_conformal_pvalue(
    past_scores: ArrayLike,
    current_score: float,
    rng: np.random.Generator | int | None = None,
    *,
    tie_key: float | None = None,
) -> float
```
Computes Vovk's smoothed online conformal p-value (`i.i.d. Unif(0, 1)` under exchangeability) for sequential e-processes.

### `BettingCUSUM`
- `__init__(alpha: float = 0.05, *, kappa: float | Sequence[float] = 0.5, bet_fraction: float = 1.0, p_floor: float = 1e-4, mode: Literal["mixture", "page_cusum"] = "mixture")`
- `reset() -> None`, `update(p_value: float) -> bool`, `update_batch(p_values: ArrayLike) -> NDArray[np.bool_]`
- `state_dict() -> dict[str, Any]`, `load_state_dict(state: Mapping[str, Any]) -> None`
- Properties: `kappas`, `kappa`, `wealth`, `threshold`, `alarm`, `steps`.

### `GuardBandDeferral` & `welch_satterthwaite_df`
- `welch_satterthwaite_df(u_components: ArrayLike, nu_components: ArrayLike) -> float`
- `GuardDecision`: `decision` (`"accept" | "reject" | "defer"`), `lower`, `upper`, `u_ai`, `u_ref`, `tur`, `straddles_low`, `straddles_high`.
- `__init__(tolerance_low: float, tolerance_high: float, *, u_ref: float = 0.0, propagate_u_ref: bool = False, ref_coverage_factor: float = 1.96, min_tur: float | None = None, w_guard: float = 0.0)`
- `decide(lower: float, upper: float, *, u_ai: float | None = None) -> GuardDecision`
- `decide_batch(lowers: ArrayLike, uppers: ArrayLike, *, u_ai: ArrayLike | float | None = None) -> dict[str, NDArray[Any]]`
- `decide_from_samples(ensemble_preds: ArrayLike, q_cal: float, *, mean_pred: float | None = None) -> GuardDecision`
- `decide_set(prediction_set: Sequence[Any]) -> Literal["accept", "reject", "defer"]`

### `ConformalCascadeGate` & `CascadeDecision`
- `CascadeDecision`: `tier` (`"fast" | "backup" | "slow"`), `reason`, `cusum_wealth`, `cusum_alarm`, `guard_decision`, `tur`.
- `__init__(cusum: BettingCUSUM | None = None, guard_band: GuardBandDeferral | None = None, *, confirm_windows: int = 1, tau_oos: float | None = None, allow_backup: bool = True)`
- `reset() -> None`, `route(*, p_value=None, residual=None, threshold=None, interval=None, backup_uncertainty=None, u_ai=None) -> CascadeDecision`

---

## `confloop.metrics`

- `beta_binomial_coverage_check(covered: ArrayLike, n_cal: int, alpha: float, *, delta: float = 0.05) -> dict[str, float | bool]`
- `winkler_score(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> NDArray[np.float64]`
- `pinball_loss(y_true: ArrayLike, y_pred: ArrayLike, tau: float) -> NDArray[np.float64]`
- `fdp_fcr(selected: ArrayLike, true_good: ArrayLike, lower: ArrayLike | None = None, upper: ArrayLike | None = None, y_true: ArrayLike | None = None) -> dict[str, float]`
- `worst_group_coverage(covered: ArrayLike, groups: ArrayLike, *, min_group_size: int = 1) -> dict[str, Any]`
- `aurc(risks: ArrayLike, scores: ArrayLike, *, higher_is_uncertain: bool = True) -> float`
- `moving_block_bootstrap_ci(x: ArrayLike, block_len: int = 24, n_boot: int = 2000, rng: np.random.Generator | int | None = None, *, alpha: float = 0.05, circular: bool = False) -> tuple[float, float, float]`
- `holm_bonferroni(pvalues: ArrayLike) -> NDArray[np.float64]`

---

## `confloop.adapters` (Lazy Optional Extras)

Submodules never import optional libraries until an adapter method/function is called; missing extras raise `ImportError` naming `pip install "confloop[<extra>]"`.

- `confloop.adapters.ribs` (`confloop[qd]`): `ConformalRibsSelector` (`split_batch`, `select_batch`, `ask_select(..., tell_selected=False, tell_mode="archive" | "full_tell")`)
- `confloop.adapters.botorch` (`confloop[bo]`): `BoTorchConformalSelector`, `botorch_posterior_select`
- `confloop.adapters.sklearn` (`confloop[sk]`): `ConformalSklearnRegressor` (`fit(..., cal_fraction=0.5, spread_fraction=0.25, fit_spread_estimator=False, ...)`, `predict(X)`, `predict_interval(X, ...)`, `predict_decision(X, ...)`, `get_params(deep=True)`, `set_params(**params)`)
- `confloop.adapters.torch` (`confloop[torch]`): `torch_ensemble_guard`, `torch_mondrian_intervals`

---

## Exceptions

- `ValueError`: Invalid probability ranges, shape mismatches, non-finite inputs, duplicate/overlapping `unit_ids`, non-monotonic timestamps, malformed or unknown `MondrianTable` schemas, partial FCR arguments, or unstepped/ambiguous online origins.
- `TypeError`: Passing `str`/`bytes` for `unit_ids`, `kappa`, or `prediction_set`, non-integer discovery indices, or non-JSON-primitive unit IDs with `include_unit_ids=True`.
- `RuntimeError`: Calling prediction/tracking methods before `fit_scale()`/`calibrate()` or `fit_uncertainty_scales()`.
- `LeakageError(RuntimeError)`: Passing `GuardedLabels` into any non-metric operator, overlapping `fit_timestamps` with `cal_timestamps`, or applying unresolved future feedback (`origin_timestamp + horizon > current_timestamp`).
