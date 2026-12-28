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
- **Cascade & metrology (`confloop.cascade`)**: Added multi-`kappa` mixtures and `mode="page_cusum"` to `BettingCUSUM` with `state_dict()` / `load_state_dict()`, explicit JCGM 106 guard-band width `w_guard`, vectorized `GuardBandDeferral.decide_batch()`, and `welch_satterthwaite_df()`.
- **Metrics (`confloop.metrics`)**: Added circular block bootstrap (`circular=True` in `moving_block_bootstrap_ci`), `worst_group_coverage()`, and `pinball_loss()`.
- **Lazy optional adapters (`confloop.adapters`)**: Added `confloop.adapters.ribs` (`confloop[qd]`), `confloop.adapters.botorch` (`confloop[bo]`), `confloop.adapters.sklearn` (`confloop[sk]`), and `confloop.adapters.torch` (`confloop[torch]`) using lazy `importlib.import_module` loading with zero core dependency impact.
- **Examples & benchmarks (`examples/`)**: Added pure NumPy/SciPy runnable examples (`01_batch_selection_qd_bo.py`, `02_mondrian_pac_rollout.py`, `03_delayed_periodic_tracking.py`, `04_cascade_metrology_deferral.py`) and scaling benchmark (`bench_core.py`).

### Changed
- Consolidated input array and scalar validators in `confloop._contracts` across all core modules.
- Vectorized `lexicographic_pvalues` to $O((m+n)\log(m+n))$ via `np.lexsort`, chunk-vectorized 1D `weighted_conformal_quantile`, and added a scalar fast-path in `DelayBlockTracker.track`.
- Replaced the $O(m)$ loop in `pac_beta_binomial_quantile` with $O(\log m)$ `scipy.special.betainc` binary search.
- Extended `reject_guarded()` to traverse mappings, tuples/lists/sets, dataclasses, object-dtype `ndarray`s, and sequences with cycle detection.
- Promoted package development status classifier from `3 - Alpha` to `4 - Beta`.

### Fixed
- Eliminated IEEE-754 `float64` timestamp precision collisions at 2026+ nanosecond epochs by handling `np.datetime64[ns]` comparisons in exact `int64` nanoseconds and rejecting `NaT` in `check_chronological_timestamps` and `DelayBlockTracker`.

## [0.1.0] - 2026-12-28

### Added
- Initial pure NumPy and SciPy core release of `confloop` with PEP 561 `py.typed` metadata and `mypy --strict` typing.
- Core operators: `BatchConformalSelector` (`C-thin`, `bh_select`, `uniform_thin`, `lexicographic_pvalues`), `MondrianHorizonCalibrator` (`pac_beta_binomial_quantile`), `DelayBlockTracker` (`Phase-ACI+`, `CalSelectPlus`, `MatchedClockControls`, `weighted_conformal_quantile`), `BettingCUSUM`, `GuardBandDeferral`, and `ConformalCascadeGate`.
- Read-only diagnostic metrics in `confloop.metrics` (`beta_binomial_coverage_check`, `winkler_score`, `fdp_fcr`, `aurc`, `moving_block_bootstrap_ci`, `holm_bonferroni`) and anti-leakage contracts (`GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`).
