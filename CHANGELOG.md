# Changelog

All notable changes to `confloop` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-28

### Added
- **Public contracts (`confloop.contracts`)**: Re-exported `GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`, `check_chronological_timestamps`, `check_disjoint_units`, and `reject_guarded`; exported `GuardedLabels`, `IsolatedRNGStreams`, and `LeakageError` from top-level `confloop`.
- **Selection (`confloop.selection`)**: Added `weighted_lexicographic_pvalues`, Benjamini–Yekutieli FCR intervals (`bh_fcr_intervals`), and `BatchConformalSelector.seen_units` / `reset_seen_units()`.
- **Mondrian calibration (`confloop.mondrian`)**: Added full calibrator JSON serialization (`MondrianHorizonCalibrator.to_dict(include_unit_ids=...)` / `from_dict()`), `schema_version=1` on `MondrianTable.to_dict()`, and asymmetric signed-residual calibration (`signed_residuals=True`, `MondrianTable.scale_bounds()`).
- **Delayed tracking (`confloop.tracking`)**: Added bounded pending queue management (`max_pending`, `expire_before()`, `dropped_pending_count_`), tolerance-based origin matching (`timestamp_tol` with dual causal non-lookahead verification), exact `np.datetime64[ns]` / `np.timedelta64` horizon support, and multi-fold chronological cross-validation (`n_folds`) in `CalSelectPlus.fit()`.
- **Cascade & metrology (`confloop.cascade`)**: Added multi-`kappa` mixtures, `mode="page_cusum"`, vectorized `update_batch()`, and `state_dict()` / `load_state_dict()` to `BettingCUSUM`; added explicit JCGM 106 guard-band width `w_guard`, vectorized `GuardBandDeferral.decide_batch()`, and `welch_satterthwaite_df()`.
- **Metrics (`confloop.metrics`)**: Added circular block bootstrap (`circular=True` in `moving_block_bootstrap_ci`), `worst_group_coverage()`, and `pinball_loss()`.
- **Lazy optional adapters (`confloop.adapters`)**: Added `confloop.adapters.ribs` (`confloop[qd]`), `confloop.adapters.botorch` (`confloop[bo]`), `confloop.adapters.sklearn` (`confloop[sk]`), and `confloop.adapters.torch` (`confloop[torch]`) with PEP 562 lazy submodule loading and zero core dependency impact.

### Changed
- Consolidated input array and scalar validators in `confloop._contracts` across all core modules and added a zero-allocation fast path in `reject_guarded()` for safe scalars and numeric arrays.
- Vectorized `lexicographic_pvalues` to $O((m+n)\log(m+n))$ via `np.lexsort`, chunk-vectorized 1D `weighted_conformal_quantile` with row binary search, single-pass aggregated `_shrunk_log_scales` via `np.bincount`/`np.add.at`, and added a scalar fast path in `DelayBlockTracker.track`.
- Replaced the $O(m)$ loop in `pac_beta_binomial_quantile` with cached $O(\log m)$ `scipy.special.betainc` binary search and single-sort stratum calibration in `MondrianHorizonCalibrator.fit_horizon()`.
- Replaced explicit index gathering in `moving_block_bootstrap_ci` with $O(n)$ prefix-sum block lookup tables, vectorized tie-averaging in `aurc()`, and vectorized 2D ensemble batches in `torch_ensemble_guard()`.
- Extended `reject_guarded()` to traverse mappings, tuples/lists/sets, dataclasses, object-dtype `ndarray`s, and sequences with cycle detection.
- Promoted package development status classifier from `3 - Alpha` to `4 - Beta`.

### Fixed
- Eliminated IEEE-754 `float64` timestamp precision collisions at 2026+ nanosecond epochs by comparing `np.datetime64[ns]` in exact `int64` nanoseconds and rejecting `NaT` in `check_chronological_timestamps` and `DelayBlockTracker`.
- Validated all inputs in `ConformalCascadeGate.route()` before updating `violation_streak` or `BettingCUSUM` state so failed calls leave e-process state unchanged.
- Split train/calibration sets by unique unit groups in `ConformalSklearnRegressor.fit()` when `allow_duplicate_units=True`, and rejected invalid `fit_spread_estimator=True` combinations.
- Added full schema validation in `MondrianTable.from_dict()`, `bfloat16` tensor conversion in `confloop.adapters.torch`, and stricter validation for duplicate indices, partial FCR arguments, and non-finite object group keys in `confloop.metrics`.

## [0.1.0] - 2026-12-28

### Added
- Initial pure NumPy and SciPy core release of `confloop` with PEP 561 `py.typed` metadata and `mypy --strict` typing.
- Core operators: `BatchConformalSelector` (`C-thin`, `bh_select`, `uniform_thin`, `lexicographic_pvalues`), `MondrianHorizonCalibrator` (`pac_beta_binomial_quantile`), `DelayBlockTracker` (`Phase-ACI+`, `CalSelectPlus`, `MatchedClockControls`, `weighted_conformal_quantile`), `BettingCUSUM`, `GuardBandDeferral`, and `ConformalCascadeGate`.
- Read-only diagnostic metrics in `confloop.metrics` (`beta_binomial_coverage_check`, `winkler_score`, `fdp_fcr`, `aurc`, `moving_block_bootstrap_ci`, `holm_bonferroni`) and anti-leakage contracts (`GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`).
