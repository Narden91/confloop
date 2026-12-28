"""Lazy scikit-learn regressor adapter (optional extra ``confloop[sk]``)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import (
    as_finite_1d,
    as_non_bool_int,
    check_disjoint_units,
    make_rng,
    reject_guarded,
    validate_probability,
)
from confloop.adapters._utils import _require_optional
from confloop.cascade import GuardBandDeferral
from confloop.mondrian import MondrianHorizonCalibrator


class _SklearnRegressorProtocol(Protocol):
    def fit(self, X: Any, y: Any, **kwargs: Any) -> Any: ...

    def predict(self, X: Any, **kwargs: Any) -> Any: ...


class ConformalSklearnRegressor:
    """Wrap any scikit-learn regressor with Mondrian conformal calibration and optional guard-band deferral."""

    def __init__(
        self,
        estimator: _SklearnRegressorProtocol,
        calibrator: MondrianHorizonCalibrator | None = None,
        guard_band: GuardBandDeferral | None = None,
        *,
        spread_estimator: _SklearnRegressorProtocol | None = None,
        return_std: bool = False,
        horizon: int = 1,
    ) -> None:
        reject_guarded(
            estimator,
            calibrator,
            guard_band,
            spread_estimator,
            return_std,
            horizon,
            context="ConformalSklearnRegressor.__init__",
        )
        if return_std and spread_estimator is not None:
            raise ValueError("Pass either return_std=True or spread_estimator, not both.")
        self.estimator = estimator
        self.calibrator = calibrator if calibrator is not None else MondrianHorizonCalibrator()
        self.guard_band = guard_band
        self.spread_estimator = spread_estimator
        self.return_std = bool(return_std)
        self.horizon = as_non_bool_int(horizon, "horizon", minimum=1)
        self.is_fitted_ = False

    def _predict_mean_and_spread(self, X: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.return_std:
            pred_out = self.estimator.predict(X, return_std=True)
            if not isinstance(pred_out, tuple) or len(pred_out) != 2:
                raise ValueError("estimator.predict(X, return_std=True) must return a (mean, std) 2-tuple.")
            means = as_finite_1d(pred_out[0], "pred_means")
            spreads = as_finite_1d(pred_out[1], "pred_spreads", non_negative=True)
            if spreads.size != means.size:
                raise ValueError(f"Mismatched lengths: means={means.size}, std={spreads.size}.")
            return means, spreads
        means = as_finite_1d(self.estimator.predict(X), "pred_means")
        if self.spread_estimator is not None:
            spreads = as_finite_1d(self.spread_estimator.predict(X), "pred_spreads", non_negative=True)
            if spreads.size != means.size:
                raise ValueError(f"Mismatched lengths: means={means.size}, spreads={spreads.size}.")
            return means, spreads
        return means, np.ones(means.size, dtype=np.float64)

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        X_cal: ArrayLike | None = None,
        y_cal: ArrayLike | None = None,
        cal_fraction: float = 0.5,
        unit_ids: Sequence[Hashable] | None = None,
        cal_unit_ids: Sequence[Hashable] | None = None,
        rng: np.random.Generator | int | None = None,
        fit_estimator: bool = True,
        fit_spread_estimator: bool = False,
        allow_duplicate_units: bool = False,
        use_pac: bool | None = None,
        spread_floor: float | None = None,
        bin_edges: ArrayLike | None = None,
    ) -> ConformalSklearnRegressor:
        """Fit estimator (optional) on training split and calibrate Mondrian intervals on disjoint calibration data."""
        _require_optional("sklearn", "sk")
        reject_guarded(
            X,
            y,
            X_cal,
            y_cal,
            cal_fraction,
            unit_ids,
            cal_unit_ids,
            rng,
            spread_floor,
            bin_edges,
            context="ConformalSklearnRegressor.fit",
        )
        if (X_cal is None) != (y_cal is None):
            raise ValueError("X_cal and y_cal must both be provided or both omitted.")
        if fit_spread_estimator and self.spread_estimator is None:
            raise ValueError("fit_spread_estimator=True requires spread_estimator to be provided.")
        if fit_spread_estimator and not fit_estimator:
            raise ValueError("fit_spread_estimator=True requires fit_estimator=True.")

        X_arr = np.asarray(X)
        y_arr = as_finite_1d(y, "y")
        if X_arr.ndim == 0 or X_arr.shape[0] != y_arr.size:
            raise ValueError(f"X first dimension must match y length ({y_arr.size}); got {X_arr.shape}.")

        if X_cal is not None and y_cal is not None:
            X_c = np.asarray(X_cal)
            y_c = as_finite_1d(y_cal, "y_cal")
            if X_c.ndim == 0 or X_c.shape[0] != y_c.size:
                raise ValueError(f"X_cal first dimension must match y_cal length ({y_c.size}); got {X_c.shape}.")
            train_seen: frozenset[Hashable] | None = None
            if unit_ids is not None:
                t_ids, train_seen = check_disjoint_units(
                    unit_ids,
                    allow_duplicates=allow_duplicate_units,
                    context="ConformalSklearnRegressor.fit(train)",
                )
                if len(t_ids) != y_arr.size:
                    raise ValueError(f"unit_ids length ({len(t_ids)}) != y length ({y_arr.size}).")
            c_uids: Sequence[Hashable] | None = None
            if cal_unit_ids is not None:
                c_ids, _ = check_disjoint_units(
                    cal_unit_ids,
                    seen_units=train_seen,
                    allow_duplicates=allow_duplicate_units,
                    context="ConformalSklearnRegressor.fit(cal)",
                )
                if len(c_ids) != y_c.size:
                    raise ValueError(f"cal_unit_ids length ({len(c_ids)}) != y_cal length ({y_c.size}).")
                c_uids = c_ids
            X_tr, y_tr = X_arr, y_arr
        else:
            if cal_unit_ids is not None:
                raise ValueError("cal_unit_ids requires X_cal and y_cal.")
            cal_frac = validate_probability(cal_fraction, "cal_fraction")
            n = y_arr.size
            if n < 2:
                raise ValueError("Need at least 2 samples to split train and calibration sets.")
            all_ids: tuple[Hashable, ...] | None = None
            if unit_ids is not None:
                all_ids, _ = check_disjoint_units(
                    unit_ids,
                    allow_duplicates=allow_duplicate_units,
                    context="ConformalSklearnRegressor.fit",
                )
                if len(all_ids) != n:
                    raise ValueError(f"unit_ids length ({len(all_ids)}) != y length ({n}).")
            if all_ids is not None and allow_duplicate_units:
                # Split by unique unit groups so duplicate unit IDs never cross train/cal.
                group_indices: dict[Hashable, list[int]] = {}
                for row_i, uid in enumerate(all_ids):
                    group_indices.setdefault(uid, []).append(row_i)
                groups = list(group_indices.values())
                n_groups = len(groups)
                if n_groups < 2:
                    raise ValueError(
                        "Need at least 2 distinct unit_ids to split train and calibration sets without leakage."
                    )
                n_cal_groups = min(max(1, round(cal_frac * n_groups)), n_groups - 1)
                perm = make_rng(rng).permutation(n_groups)
                cal_idx = np.asarray([i for g in perm[:n_cal_groups] for i in groups[int(g)]], dtype=np.intp)
                tr_idx = np.asarray([i for g in perm[n_cal_groups:] for i in groups[int(g)]], dtype=np.intp)
            else:
                n_cal = min(max(1, round(cal_frac * n)), n - 1)
                perm = make_rng(rng).permutation(n)
                cal_idx, tr_idx = perm[:n_cal], perm[n_cal:]
            X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_c, y_c = X_arr[cal_idx], y_arr[cal_idx]
            c_uids = [all_ids[int(i)] for i in cal_idx] if all_ids is not None else None

        if fit_estimator:
            self.estimator.fit(X_tr, y_tr)
            if fit_spread_estimator and self.spread_estimator is not None:
                tr_preds = as_finite_1d(self.estimator.predict(X_tr), "train_preds")
                self.spread_estimator.fit(X_tr, np.abs(y_tr - tr_preds))

        cal_preds, cal_spreads = self._predict_mean_and_spread(X_c)
        self.calibrator.fit_horizon(
            self.horizon,
            cal_preds,
            y_c,
            cal_spreads,
            unit_ids=c_uids,
            allow_duplicate_units=allow_duplicate_units,
            use_pac=use_pac,
            spread_floor=spread_floor,
            bin_edges=bin_edges,
        )
        self.is_fitted_ = True
        return self

    def predict_interval(
        self,
        X: ArrayLike,
        *,
        unit_ids: Sequence[Hashable] | None = None,
        allow_overlapping_units: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict calibrated ``(lower, upper)`` intervals for inputs ``X``."""
        _require_optional("sklearn", "sk")
        reject_guarded(X, unit_ids, context="ConformalSklearnRegressor.predict_interval")
        if not self.is_fitted_ and self.horizon not in self.calibrator.horizons:
            raise RuntimeError("ConformalSklearnRegressor must be fitted before calling predict_interval.")
        preds, spreads = self._predict_mean_and_spread(X)
        return self.calibrator.predict_interval(
            self.horizon,
            preds,
            spreads,
            unit_ids=unit_ids,
            allow_overlapping_units=allow_overlapping_units,
        )

    def predict_decision(
        self,
        X: ArrayLike,
        *,
        unit_ids: Sequence[Hashable] | None = None,
        allow_overlapping_units: bool = False,
    ) -> dict[str, NDArray[Any]]:
        """Predict calibrated intervals and evaluate JCGM 101/106 guard-band decisions."""
        _require_optional("sklearn", "sk")
        if self.guard_band is None:
            raise ValueError("guard_band must be provided to call predict_decision.")
        reject_guarded(X, unit_ids, context="ConformalSklearnRegressor.predict_decision")
        if not self.is_fitted_ and self.horizon not in self.calibrator.horizons:
            raise RuntimeError("ConformalSklearnRegressor must be fitted before calling predict_decision.")
        preds, spreads = self._predict_mean_and_spread(X)
        lowers, uppers = self.calibrator.predict_interval(
            self.horizon,
            preds,
            spreads,
            unit_ids=unit_ids,
            allow_overlapping_units=allow_overlapping_units,
        )
        return self.guard_band.decide_batch(lowers, uppers, u_ai=spreads)


__all__ = ["ConformalSklearnRegressor"]
