"""Mondrian horizon-indexed conformal calibrator with PAC-Bayes Beta-Binomial bounds."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import check_disjoint_units, reject_guarded, validate_probability

FloatArray = NDArray[np.float64]


def _as_finite_1d(values: ArrayLike, name: str, *, non_negative: bool = False) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D array.")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return arr


def _positive_median(values: FloatArray) -> float:
    med = float(np.median(values))
    if med > 1e-8:
        return med
    mean = float(np.mean(values))
    return mean if mean > 1e-8 else 1.0


def _enc(value: float) -> float | str:
    val = float(value)
    if math.isnan(val):
        raise ValueError("Cannot serialize NaN in MondrianTable.")
    return ("inf" if val > 0.0 else "-inf") if math.isinf(val) else val


def _dec(value: Any) -> float:
    val = float(value)
    if math.isnan(val):
        raise ValueError("Cannot deserialize NaN in MondrianTable.")
    return val


def _dec_arr(values: Any) -> FloatArray:
    arr = np.array([_dec(x) for x in values], dtype=np.float64)
    arr.setflags(write=False)
    return arr


def pac_beta_binomial_quantile(scores: ArrayLike, alpha: float, delta: float) -> float:
    """Return smallest order statistic r achieving Beta(r, m+1-r) >= 1-alpha w.p. >= 1-delta."""
    reject_guarded(scores, alpha, delta, context="pac_beta_binomial_quantile")
    arr = _as_finite_1d(scores, "scores")
    alpha_f, delta_f = validate_probability(alpha, "alpha"), validate_probability(delta, "delta")
    m, target = arr.size, 1.0 - delta_f
    log_q, log_a, lgamma_m1 = math.log(1.0 - alpha_f), math.log(alpha_f), math.lgamma(m + 1)
    ordered, cdf = np.sort(arr), 0.0
    for j in range(m):
        cdf += math.exp(min(lgamma_m1 - math.lgamma(j + 1) - math.lgamma(m - j + 1) + j * log_q + (m - j) * log_a, 0.0))
        if cdf >= target:
            return float(ordered[j])
    return math.inf


@dataclass(frozen=True)
class MondrianTable:
    """Serialized conformal scale table for one prediction horizon."""

    horizon: int
    alpha: float
    delta: float | None
    num_strata: int
    bin_edges: FloatArray
    scales: FloatArray
    stratum_counts: tuple[int, ...]
    spread_floor: float
    u_max: float
    u1_scale: float | None = None
    u2_scale: float | None = None
    cal_scores: tuple[FloatArray, ...] | None = None

    def stratum_index(self, pred_returns: ArrayLike) -> NDArray[np.intp]:
        """Map 1D predicted returns into Mondrian stratum indices in [0, num_strata)."""
        reject_guarded(pred_returns, context="MondrianTable.stratum_index")
        return np.searchsorted(self.bin_edges, _as_finite_1d(pred_returns, "pred_returns"), side="left")

    def scale(self, pred_returns: ArrayLike, raw_spreads: ArrayLike) -> FloatArray:
        """Compute calibrated interval half-widths ``scales[g] * max(raw_spreads, spread_floor)``."""
        reject_guarded(pred_returns, raw_spreads, context="MondrianTable.scale")
        preds, spreads = _as_finite_1d(pred_returns, "pred_returns"), _as_finite_1d(raw_spreads, "raw_spreads", non_negative=True)
        if preds.size != spreads.size:
            raise ValueError(f"Mismatched lengths: pred_returns={preds.size}, raw_spreads={spreads.size}.")
        return np.asarray(self.scales[np.searchsorted(self.bin_edges, preds, side="left")] * np.maximum(spreads, self.spread_floor), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize table to JSON-safe Python primitives."""
        return {
            "horizon": int(self.horizon), "alpha": _enc(self.alpha), "delta": None if self.delta is None else _enc(self.delta),
            "num_strata": int(self.num_strata), "bin_edges": [_enc(float(x)) for x in self.bin_edges],
            "scales": [_enc(float(x)) for x in self.scales], "stratum_counts": [int(c) for c in self.stratum_counts],
            "spread_floor": _enc(self.spread_floor), "u_max": _enc(self.u_max),
            "u1_scale": None if self.u1_scale is None else _enc(self.u1_scale),
            "u2_scale": None if self.u2_scale is None else _enc(self.u2_scale),
            "cal_scores": None if self.cal_scores is None else [[_enc(float(x)) for x in a] for a in self.cal_scores],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MondrianTable:
        """Reconstruct a MondrianTable from ``to_dict()`` with read-only NumPy arrays."""
        cal_raw = data.get("cal_scores")
        return cls(
            horizon=int(data["horizon"]), alpha=_dec(data["alpha"]), delta=None if data.get("delta") is None else _dec(data["delta"]),
            num_strata=int(data["num_strata"]), bin_edges=_dec_arr(data["bin_edges"]), scales=_dec_arr(data["scales"]),
            stratum_counts=tuple(int(c) for c in data["stratum_counts"]), spread_floor=_dec(data["spread_floor"]), u_max=_dec(data["u_max"]),
            u1_scale=None if data.get("u1_scale") is None else _dec(data["u1_scale"]),
            u2_scale=None if data.get("u2_scale") is None else _dec(data["u2_scale"]),
            cal_scores=None if cal_raw is None else tuple(_dec_arr(a) for a in cal_raw),
        )


class MondrianHorizonCalibrator:
    """Horizon-indexed Mondrian split-conformal and PAC-Bayes calibrator."""

    def __init__(
        self, n_strata: int = 4, alpha: float = 0.10, delta: float | None = 0.10, min_stratum_size: int = 40,
        *, fallback_strata: int = 3, floor_quantile: float = 0.05, u_max_quantile: float = 0.95,
    ) -> None:
        for val, name in ((n_strata, "n_strata"), (min_stratum_size, "min_stratum_size"), (fallback_strata, "fallback_strata")):
            if isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be >= 1; got {val!r}.")
        self.n_strata, self.min_stratum_size, self.fallback_strata = int(n_strata), int(min_stratum_size), int(fallback_strata)
        self.alpha = validate_probability(alpha, "alpha")
        self.delta = None if delta is None else validate_probability(delta, "delta")
        self.floor_quantile = validate_probability(floor_quantile, "floor_quantile", open_low=False)
        self.u_max_quantile = validate_probability(u_max_quantile, "u_max_quantile")
        self._tables: dict[int, MondrianTable] = {}
        self.fitted_unit_ids_: dict[int, frozenset[Hashable]] = {}
        self._latest_uncertainty_scales: tuple[float, float] | None = None
        self._seen_scale_units: set[Hashable] = set()

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted(self._tables))

    def get_table(self, horizon: int) -> MondrianTable:
        if horizon not in self._tables:
            raise KeyError(f"Horizon {horizon} is not fitted. Fitted: {self.horizons}")
        return self._tables[horizon]

    def _select_stratum_count(self, m: int) -> int:
        if m >= self.n_strata * self.min_stratum_size:
            return self.n_strata
        if m >= self.fallback_strata * self.min_stratum_size:
            return self.fallback_strata
        raise ValueError(f"Need at least {self.fallback_strata * self.min_stratum_size} calibration units; got {m}.")

    def _check_test_units(self, horizon: int, n: int, unit_ids: Sequence[Hashable] | None, allow_overlapping: bool) -> None:
        if unit_ids is None:
            return
        if isinstance(unit_ids, (str, bytes)):
            raise TypeError("unit_ids must be a sequence of IDs, not str/bytes.")
        ids = tuple(unit_ids)
        if len(ids) != n:
            raise ValueError(f"unit_ids length ({len(ids)}) must match input length ({n}).")
        seen = self.fitted_unit_ids_.get(horizon)
        if not allow_overlapping and seen and frozenset(ids).intersection(seen):
            raise ValueError(f"Overlapping unit IDs with horizon {horizon} fit split.")

    def fit_uncertainty_scales(
        self, u1_cal: ArrayLike, u2_cal: ArrayLike, *, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False
    ) -> tuple[float, float]:
        """Fit standardized uncertainty reference scales (s1, s2) strictly on calibration/val data."""
        reject_guarded(u1_cal, u2_cal, unit_ids, context="fit_uncertainty_scales")
        a1, a2 = _as_finite_1d(u1_cal, "u1_cal", non_negative=True), _as_finite_1d(u2_cal, "u2_cal", non_negative=True)
        if a1.size != a2.size:
            raise ValueError(f"Mismatched lengths: u1_cal={a1.size}, u2_cal={a2.size}.")
        if unit_ids is not None:
            seen = None if allow_duplicate_units else self._seen_scale_units
            ids, uniq = check_disjoint_units(unit_ids, seen_units=seen, allow_duplicates=allow_duplicate_units, context="fit_uncertainty_scales")
            if len(ids) != a1.size:
                raise ValueError(f"unit_ids length ({len(ids)}) != u1_cal length ({a1.size}).")
            if not allow_duplicate_units:
                self._seen_scale_units.update(uniq)
        self._latest_uncertainty_scales = (_positive_median(a1), _positive_median(a2))
        return self._latest_uncertainty_scales

    def combine_uncertainty(
        self, u1: ArrayLike, u2: ArrayLike, *, horizon: int | None = None, scales: tuple[float, float] | None = None
    ) -> FloatArray:
        """Combine two spread signals via standardized Euclidean quadrature."""
        reject_guarded(u1, u2, horizon, scales, context="combine_uncertainty")
        a1, a2 = _as_finite_1d(u1, "u1", non_negative=True), _as_finite_1d(u2, "u2", non_negative=True)
        if a1.size != a2.size:
            raise ValueError(f"Mismatched lengths: u1={a1.size}, u2={a2.size}.")
        if scales is not None:
            s1, s2 = float(scales[0]), float(scales[1])
            if not (math.isfinite(s1) and math.isfinite(s2) and s1 > 0.0 and s2 > 0.0):
                raise ValueError(f"scales must be finite and positive; got {scales!r}.")
        elif horizon is not None:
            table = self.get_table(horizon)
            if table.u1_scale is None or table.u2_scale is None:
                raise RuntimeError(f"u1_scale/u2_scale are unset for horizon {horizon}; fit scales first.")
            s1, s2 = table.u1_scale, table.u2_scale
        elif self._latest_uncertainty_scales is not None:
            s1, s2 = self._latest_uncertainty_scales
        else:
            raise RuntimeError("Uncertainty scales have not been fitted; call fit_uncertainty_scales first.")
        return np.asarray(np.hypot(a1 / s1, a2 / s2), dtype=np.float64)

    def _resolve_spreads(
        self, m: int, raw_spreads: ArrayLike | None, u1: ArrayLike | None, u2: ArrayLike | None,
        val_raw_spreads: ArrayLike | None, val_u1: ArrayLike | None, val_u2: ArrayLike | None,
    ) -> tuple[FloatArray, FloatArray | None, float | None, float | None]:
        val_sp = None if val_raw_spreads is None else _as_finite_1d(val_raw_spreads, "val_raw_spreads", non_negative=True)
        if raw_spreads is not None:
            if any(x is not None for x in (u1, u2, val_u1, val_u2)):
                raise ValueError("Pass either raw_spreads or (u1, u2), not both.")
            spreads = _as_finite_1d(raw_spreads, "raw_spreads", non_negative=True)
            if spreads.size != m:
                raise ValueError(f"raw_spreads length ({spreads.size}) != pred_returns length ({m}).")
            return spreads, val_sp, None, None
        if u1 is None or u2 is None:
            raise ValueError("Must provide either raw_spreads or both u1 and u2.")
        u1_arr, u2_arr = _as_finite_1d(u1, "u1", non_negative=True), _as_finite_1d(u2, "u2", non_negative=True)
        if u1_arr.size != m or u2_arr.size != m or (val_u1 is None) != (val_u2 is None):
            raise ValueError("u1/u2 must align with pred_returns and val_u1/val_u2 must be paired.")
        if val_u1 is not None and val_u2 is not None:
            if val_sp is not None:
                raise ValueError("Pass either val_raw_spreads or (val_u1, val_u2), not both.")
            vu1, vu2 = _as_finite_1d(val_u1, "val_u1", non_negative=True), _as_finite_1d(val_u2, "val_u2", non_negative=True)
            if vu1.size != vu2.size:
                raise ValueError("val_u1 and val_u2 must have equal length.")
            s1, s2 = _positive_median(vu1), _positive_median(vu2)
            val_sp = np.asarray(np.hypot(vu1 / s1, vu2 / s2), dtype=np.float64)
        else:
            s1, s2 = _positive_median(u1_arr), _positive_median(u2_arr)
        self._latest_uncertainty_scales = (s1, s2)
        return np.asarray(np.hypot(u1_arr / s1, u2_arr / s2), dtype=np.float64), val_sp, s1, s2

    def _resolve_strata(
        self, preds: FloatArray, val_preds: FloatArray | None, bin_edges: ArrayLike | None
    ) -> tuple[int, FloatArray, list[NDArray[np.intp]]]:
        m = preds.size
        if bin_edges is not None:
            edges = np.asarray(bin_edges, dtype=np.float64).reshape(-1)
            if (edges.size > 0 and not np.all(np.isfinite(edges))) or (edges.size > 1 and np.any(np.diff(edges) < 0.0)):
                raise ValueError("bin_edges must be finite and sorted in non-decreasing order.")
            num_strata = int(edges.size + 1)
            groups = [np.flatnonzero(np.searchsorted(edges, preds, side="left") == g) for g in range(num_strata)]
            if len(groups) > 1 and any(g.size == 0 or (m >= self.min_stratum_size and g.size < self.min_stratum_size) for g in groups):
                num_strata = self._select_stratum_count(m)
                groups = list(np.array_split(np.argsort(preds, kind="mergesort"), num_strata))
                edges = np.array([preds[g[-1]] for g in groups[:-1]], dtype=np.float64)
            return num_strata, edges, groups
        num_strata = self._select_stratum_count(m)
        if val_preds is not None and num_strata > 1:
            val_edges = np.quantile(val_preds, np.linspace(0.0, 1.0, num_strata + 1)[1:-1]).astype(np.float64)
            val_groups = [np.flatnonzero(np.searchsorted(val_edges, preds, side="left") == g) for g in range(num_strata)]
            if all(g.size >= self.min_stratum_size for g in val_groups):
                return num_strata, val_edges, val_groups
        groups = list(np.array_split(np.argsort(preds, kind="mergesort"), num_strata))
        return num_strata, np.array([preds[g[-1]] for g in groups[:-1]], dtype=np.float64), groups

    def fit_horizon(
        self, horizon: int, pred_returns: ArrayLike, target_returns: ArrayLike, raw_spreads: ArrayLike | None = None,
        *, u1: ArrayLike | None = None, u2: ArrayLike | None = None, unit_ids: Sequence[Hashable] | None = None,
        val_pred_returns: ArrayLike | None = None, val_raw_spreads: ArrayLike | None = None,
        val_u1: ArrayLike | None = None, val_u2: ArrayLike | None = None, val_unit_ids: Sequence[Hashable] | None = None,
        allow_duplicate_units: bool = False, use_pac: bool | None = None,
        spread_floor: float | None = None, bin_edges: ArrayLike | None = None,
    ) -> MondrianTable:
        """Fit a Mondrian conformal table for ``horizon`` with strict unit and split isolation."""
        reject_guarded(
            horizon, pred_returns, target_returns, raw_spreads, u1, u2, unit_ids,
            val_pred_returns, val_raw_spreads, val_u1, val_u2, val_unit_ids, spread_floor, bin_edges, context="fit_horizon",
        )
        if isinstance(horizon, bool) or horizon < 1:
            raise ValueError(f"horizon must be >= 1; got {horizon!r}.")
        if use_pac is True and self.delta is None:
            raise ValueError("use_pac=True requires delta to be set (not None).")
        apply_pac = (self.delta is not None) if use_pac is None else bool(use_pac)
        preds, targets = _as_finite_1d(pred_returns, "pred_returns"), _as_finite_1d(target_returns, "target_returns")
        if preds.size != targets.size:
            raise ValueError(f"Mismatched lengths: pred_returns={preds.size}, target_returns={targets.size}.")
        m = preds.size

        cal_uid_set: frozenset[Hashable] = frozenset()
        if unit_ids is not None:
            cal_ids, cal_uid_set = check_disjoint_units(unit_ids, allow_duplicates=allow_duplicate_units, context=f"fit_horizon(h={horizon})")
            if len(cal_ids) != m:
                raise ValueError(f"unit_ids length ({len(cal_ids)}) != pred_returns length ({m}).")
        val_uid_set: frozenset[Hashable] = frozenset()
        val_ids: tuple[Hashable, ...] = ()
        if val_unit_ids is not None:
            val_ids, val_uid_set = check_disjoint_units(
                val_unit_ids, seen_units=cal_uid_set if unit_ids is not None else None, allow_duplicates=allow_duplicate_units, context=f"fit_horizon_val(h={horizon})"
            )

        spreads, val_sp, u1_scale, u2_scale = self._resolve_spreads(m, raw_spreads, u1, u2, val_raw_spreads, val_u1, val_u2)
        val_preds = None if val_pred_returns is None else _as_finite_1d(val_pred_returns, "val_pred_returns")
        if val_unit_ids is not None:
            for v_name, v_arr in (("val_pred_returns", val_preds), ("val_spreads", val_sp)):
                if v_arr is not None and len(val_ids) != v_arr.size:
                    raise ValueError(f"val_unit_ids length ({len(val_ids)}) != {v_name} length ({v_arr.size}).")
        if spread_floor is not None:
            fv = float(spread_floor)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"spread_floor must be finite and non-negative; got {spread_floor!r}.")
            resolved_floor = max(fv, 1e-6)
        else:
            resolved_floor = max(float(np.quantile(val_sp if val_sp is not None else spreads, self.floor_quantile)), 1e-6)

        residuals = np.abs(preds - targets) / np.maximum(spreads, resolved_floor)
        num_strata, edges, groups = self._resolve_strata(preds, val_preds, bin_edges)
        if apply_pac:
            assert self.delta is not None
            dg = self.delta / len(groups)
            scales = np.array([pac_beta_binomial_quantile(residuals[g], self.alpha, dg) for g in groups], dtype=np.float64)
        else:
            scales = np.array([math.inf if math.ceil((g.size + 1) * (1.0 - self.alpha)) > g.size else float(np.sort(residuals[g])[math.ceil((g.size + 1) * (1.0 - self.alpha)) - 1]) for g in groups], dtype=np.float64)

        edges.setflags(write=False)
        scales.setflags(write=False)
        cal_scores_list: list[FloatArray] = []
        cal_spreads = np.empty_like(spreads)
        for g_idx, g in enumerate(groups):
            sg = np.sort(residuals[g]).astype(np.float64, copy=False)
            sg.setflags(write=False)
            cal_scores_list.append(sg)
            cal_spreads[g] = scales[g_idx] * np.maximum(spreads[g], resolved_floor)
        finite_cal = cal_spreads[np.isfinite(cal_spreads)]
        u_max = float(np.quantile(finite_cal, self.u_max_quantile)) if finite_cal.size else math.inf
        table = MondrianTable(
            horizon=int(horizon), alpha=self.alpha, delta=self.delta if apply_pac else None, num_strata=num_strata, bin_edges=edges, scales=scales,
            stratum_counts=tuple(int(g.size) for g in groups), spread_floor=resolved_floor, u_max=u_max, u1_scale=u1_scale, u2_scale=u2_scale, cal_scores=tuple(cal_scores_list),
        )
        self._tables[int(horizon)], self.fitted_unit_ids_[int(horizon)] = table, cal_uid_set | val_uid_set
        return table

    def scale(self, horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids: Sequence[Hashable] | None = None, allow_overlapping_units: bool = False) -> FloatArray:
        """Compute calibrated interval half-widths for ``horizon``."""
        reject_guarded(horizon, pred_returns, raw_spreads, unit_ids, context="MondrianHorizonCalibrator.scale")
        table, preds = self.get_table(horizon), _as_finite_1d(pred_returns, "pred_returns")
        self._check_test_units(horizon, preds.size, unit_ids, allow_overlapping_units)
        return table.scale(preds, raw_spreads)

    def predict_interval(self, horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids: Sequence[Hashable] | None = None, allow_overlapping_units: bool = False) -> tuple[FloatArray, FloatArray]:
        """Return calibrated ``(lower, upper)`` prediction intervals for ``horizon``."""
        reject_guarded(pred_returns, raw_spreads, unit_ids, context="predict_interval")
        preds = _as_finite_1d(pred_returns, "pred_returns")
        widths = self.scale(horizon, preds, raw_spreads, unit_ids=unit_ids, allow_overlapping_units=allow_overlapping_units)
        return np.asarray(preds - widths, dtype=np.float64), np.asarray(preds + widths, dtype=np.float64)

    def stratum_coverage(self, horizon: int, pred_returns: ArrayLike, target_returns: ArrayLike, raw_spreads: ArrayLike, *, unit_ids: Sequence[Hashable] | None = None, allow_overlapping_units: bool = False) -> dict[int, float]:
        """Evaluate empirical per-stratum coverage on a disjoint test split."""
        reject_guarded(pred_returns, target_returns, raw_spreads, unit_ids, context="stratum_coverage")
        table = self.get_table(horizon)
        preds, targets = _as_finite_1d(pred_returns, "pred_returns"), _as_finite_1d(target_returns, "target_returns")
        if preds.size != targets.size:
            raise ValueError(f"Mismatched lengths: pred_returns={preds.size}, target_returns={targets.size}.")
        self._check_test_units(horizon, preds.size, unit_ids, allow_overlapping_units)
        covered = np.abs(preds - targets) <= table.scale(preds, raw_spreads)
        strata = table.stratum_index(preds)
        return {g: float(np.mean(covered[strata == g])) for g in range(table.num_strata) if np.any(strata == g)}


__all__ = ["MondrianHorizonCalibrator", "MondrianTable", "pac_beta_binomial_quantile"]
