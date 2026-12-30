"""Mondrian horizon-indexed conformal calibrator with PAC-Bayes Beta-Binomial bounds."""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betainc

from confloop._contracts import (
    as_finite_1d,
    as_finite_float,
    as_non_bool_int,
    check_disjoint_units,
    reject_guarded,
    validate_probability,
)

FloatArray = NDArray[np.float64]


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


def _validate_json_unit_id(unit_id: Hashable) -> str | int | float | bool | None:
    if unit_id is None or isinstance(unit_id, (str, bool, int, float)):
        if isinstance(unit_id, float) and not math.isfinite(unit_id):
            raise ValueError(f"Unit ID float must be finite; got {unit_id!r}.")
        return unit_id
    raise TypeError(
        f"Unit IDs must be JSON primitives (str | int | float | bool | None) when include_unit_ids=True; "
        f"got {type(unit_id).__name__}."
    )


@lru_cache(maxsize=4096)
def _pac_order_index(m: int, alpha: float, delta: float) -> int | None:
    target = 1.0 - delta
    if float(betainc(1, m, alpha)) < target:
        return None
    lo, hi = 0, m - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if float(betainc(m - mid, mid + 1, alpha)) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def pac_beta_binomial_quantile(scores: ArrayLike, alpha: float, delta: float) -> float:
    """Return smallest order statistic r achieving Beta(r, m+1-r) >= 1-alpha w.p. >= 1-delta."""
    reject_guarded(scores, alpha, delta, context="pac_beta_binomial_quantile")
    arr = as_finite_1d(scores, "scores")
    alpha_f, delta_f = validate_probability(alpha, "alpha"), validate_probability(delta, "delta")
    idx = _pac_order_index(arr.size, alpha_f, delta_f)
    if idx is None:
        return math.inf
    return float(np.partition(arr, idx)[idx])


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
    asymmetric: bool = False
    scales_lower: FloatArray | None = None
    scales_upper: FloatArray | None = None

    def stratum_index(self, pred_returns: ArrayLike) -> NDArray[np.intp]:
        """Map 1D predicted returns into Mondrian stratum indices in [0, num_strata)."""
        reject_guarded(pred_returns, context="MondrianTable.stratum_index")
        return np.searchsorted(self.bin_edges, as_finite_1d(pred_returns, "pred_returns"), side="left")

    def _scale_lookup(
        self, pred_returns: ArrayLike, raw_spreads: ArrayLike, context: str
    ) -> tuple[NDArray[np.intp], FloatArray]:
        reject_guarded(pred_returns, raw_spreads, context=context)
        preds = as_finite_1d(pred_returns, "pred_returns")
        spreads = as_finite_1d(raw_spreads, "raw_spreads", non_negative=True)
        if preds.size != spreads.size:
            raise ValueError(f"Mismatched lengths: pred_returns={preds.size}, raw_spreads={spreads.size}.")
        return np.searchsorted(self.bin_edges, preds, side="left"), np.maximum(spreads, self.spread_floor)

    def scale_bounds(self, pred_returns: ArrayLike, raw_spreads: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Compute calibrated ``(lower_half_width, upper_half_width)`` arrays."""
        idx, eff_spreads = self._scale_lookup(pred_returns, raw_spreads, "MondrianTable.scale_bounds")
        if self.asymmetric:
            if self.scales_lower is None or self.scales_upper is None:
                raise ValueError("asymmetric MondrianTable requires scales_lower and scales_upper.")
            return (
                np.asarray(self.scales_lower[idx] * eff_spreads, dtype=np.float64),
                np.asarray(self.scales_upper[idx] * eff_spreads, dtype=np.float64),
            )
        hw = np.asarray(self.scales[idx] * eff_spreads, dtype=np.float64)
        return hw, hw

    def scale(self, pred_returns: ArrayLike, raw_spreads: ArrayLike) -> FloatArray:
        """Compute calibrated interval half-widths ``scales[g] * max(raw_spreads, spread_floor)``."""
        idx, eff_spreads = self._scale_lookup(pred_returns, raw_spreads, "MondrianTable.scale")
        return np.asarray(self.scales[idx] * eff_spreads, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize table to JSON-safe Python primitives."""
        return {
            "schema_version": 1,
            "horizon": int(self.horizon),
            "alpha": _enc(self.alpha),
            "delta": None if self.delta is None else _enc(self.delta),
            "num_strata": int(self.num_strata),
            "bin_edges": [_enc(float(x)) for x in self.bin_edges],
            "scales": [_enc(float(x)) for x in self.scales],
            "stratum_counts": [int(c) for c in self.stratum_counts],
            "spread_floor": _enc(self.spread_floor),
            "u_max": _enc(self.u_max),
            "u1_scale": None if self.u1_scale is None else _enc(self.u1_scale),
            "u2_scale": None if self.u2_scale is None else _enc(self.u2_scale),
            "cal_scores": None if self.cal_scores is None else [[_enc(float(x)) for x in a] for a in self.cal_scores],
            "asymmetric": bool(self.asymmetric),
            "scales_lower": None if self.scales_lower is None else [_enc(float(x)) for x in self.scales_lower],
            "scales_upper": None if self.scales_upper is None else [_enc(float(x)) for x in self.scales_upper],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MondrianTable:
        """Reconstruct a MondrianTable from ``to_dict()`` with read-only NumPy arrays."""
        schema_version = data.get("schema_version", 1)
        if isinstance(schema_version, bool) or schema_version != 1:
            raise ValueError(f"Unsupported MondrianTable schema_version: {schema_version!r}.")
        horizon = as_non_bool_int(data["horizon"], "horizon", minimum=1)
        alpha = validate_probability(_dec(data["alpha"]), "alpha")
        delta = None if data.get("delta") is None else validate_probability(_dec(data["delta"]), "delta")
        num_strata = as_non_bool_int(data["num_strata"], "num_strata", minimum=1)
        bin_edges = _dec_arr(data["bin_edges"])
        if (
            bin_edges.ndim != 1
            or bin_edges.size != num_strata - 1
            or (bin_edges.size > 0 and not np.all(np.isfinite(bin_edges)))
            or (bin_edges.size > 1 and np.any(np.diff(bin_edges) < 0.0))
        ):
            raise ValueError(
                f"bin_edges must be a finite non-decreasing 1D array of length {num_strata - 1}."
            )
        scales = _dec_arr(data["scales"])
        if scales.ndim != 1 or scales.size != num_strata or np.any(scales < 0.0):
            raise ValueError(f"scales must be a non-negative 1D array of length {num_strata}.")
        stratum_counts = tuple(as_non_bool_int(c, "stratum_counts", minimum=0) for c in data["stratum_counts"])
        if len(stratum_counts) != num_strata:
            raise ValueError(f"stratum_counts length ({len(stratum_counts)}) != num_strata ({num_strata}).")
        spread_floor = as_finite_float(_dec(data["spread_floor"]), "spread_floor", non_negative=True)
        if spread_floor <= 0.0:
            raise ValueError(f"spread_floor must be strictly positive; got {spread_floor!r}.")
        u_max = as_finite_float(_dec(data["u_max"]), "u_max", allow_inf=True, non_negative=True)
        u1_scale = None if data.get("u1_scale") is None else as_finite_float(_dec(data["u1_scale"]), "u1_scale")
        u2_scale = None if data.get("u2_scale") is None else as_finite_float(_dec(data["u2_scale"]), "u2_scale")
        if (u1_scale is not None and u1_scale <= 0.0) or (u2_scale is not None and u2_scale <= 0.0):
            raise ValueError("u1_scale and u2_scale must be strictly positive when provided.")
        cal_raw = data.get("cal_scores")
        cal_scores: tuple[FloatArray, ...] | None = None
        if cal_raw is not None:
            cal_scores = tuple(_dec_arr(a) for a in cal_raw)
            if len(cal_scores) != num_strata or any(a.ndim != 1 for a in cal_scores):
                raise ValueError(f"cal_scores must contain {num_strata} 1D arrays.")
        asymmetric = bool(data.get("asymmetric", False))
        s_lo_raw, s_hi_raw = data.get("scales_lower"), data.get("scales_upper")
        s_lo = None if s_lo_raw is None else _dec_arr(s_lo_raw)
        s_hi = None if s_hi_raw is None else _dec_arr(s_hi_raw)
        if asymmetric and (s_lo is None or s_hi is None):
            raise ValueError("asymmetric MondrianTable requires scales_lower and scales_upper.")
        if s_lo is not None and (s_lo.ndim != 1 or s_lo.size != num_strata):
            raise ValueError(f"scales_lower must be a 1D array of length {num_strata}.")
        if s_hi is not None and (s_hi.ndim != 1 or s_hi.size != num_strata):
            raise ValueError(f"scales_upper must be a 1D array of length {num_strata}.")
        return cls(
            horizon=horizon,
            alpha=alpha,
            delta=delta,
            num_strata=num_strata,
            bin_edges=bin_edges,
            scales=scales,
            stratum_counts=stratum_counts,
            spread_floor=spread_floor,
            u_max=u_max,
            u1_scale=u1_scale,
            u2_scale=u2_scale,
            cal_scores=cal_scores,
            asymmetric=asymmetric,
            scales_lower=s_lo,
            scales_upper=s_hi,
        )


class MondrianHorizonCalibrator:
    """Horizon-indexed Mondrian split-conformal and PAC-Bayes calibrator."""

    def __init__(
        self,
        n_strata: int = 4,
        alpha: float = 0.10,
        delta: float | None = 0.10,
        min_stratum_size: int = 40,
        *,
        fallback_strata: int = 3,
        floor_quantile: float = 0.05,
        u_max_quantile: float = 0.95,
    ) -> None:
        self.n_strata = as_non_bool_int(n_strata, "n_strata", minimum=1)
        self.min_stratum_size = as_non_bool_int(min_stratum_size, "min_stratum_size", minimum=1)
        self.fallback_strata = as_non_bool_int(fallback_strata, "fallback_strata", minimum=1)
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

    def _check_test_units(
        self, horizon: int, n: int, unit_ids: Sequence[Hashable] | None, allow_overlapping: bool
    ) -> None:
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
        self,
        u1_cal: ArrayLike,
        u2_cal: ArrayLike,
        *,
        unit_ids: Sequence[Hashable] | None = None,
        allow_duplicate_units: bool = False,
    ) -> tuple[float, float]:
        """Fit standardized uncertainty reference scales (s1, s2) strictly on calibration/val data."""
        reject_guarded(u1_cal, u2_cal, unit_ids, context="fit_uncertainty_scales")
        a1 = as_finite_1d(u1_cal, "u1_cal", non_negative=True)
        a2 = as_finite_1d(u2_cal, "u2_cal", non_negative=True)
        if a1.size != a2.size:
            raise ValueError(f"Mismatched lengths: u1_cal={a1.size}, u2_cal={a2.size}.")
        if unit_ids is not None:
            seen = None if allow_duplicate_units else self._seen_scale_units
            ids, uniq = check_disjoint_units(
                unit_ids, seen_units=seen, allow_duplicates=allow_duplicate_units, context="fit_uncertainty_scales"
            )
            if len(ids) != a1.size:
                raise ValueError(f"unit_ids length ({len(ids)}) != u1_cal length ({a1.size}).")
            if not allow_duplicate_units:
                self._seen_scale_units.update(uniq)
        self._latest_uncertainty_scales = (_positive_median(a1), _positive_median(a2))
        return self._latest_uncertainty_scales

    def combine_uncertainty(
        self,
        u1: ArrayLike,
        u2: ArrayLike,
        *,
        horizon: int | None = None,
        scales: tuple[float, float] | None = None,
    ) -> FloatArray:
        """Combine two spread signals via standardized Euclidean quadrature."""
        reject_guarded(u1, u2, horizon, scales, context="combine_uncertainty")
        a1 = as_finite_1d(u1, "u1", non_negative=True)
        a2 = as_finite_1d(u2, "u2", non_negative=True)
        if a1.size != a2.size:
            raise ValueError(f"Mismatched lengths: u1={a1.size}, u2={a2.size}.")
        if scales is not None:
            s1 = as_finite_float(scales[0], "scales[0]", non_negative=True)
            s2 = as_finite_float(scales[1], "scales[1]", non_negative=True)
            if s1 <= 0.0 or s2 <= 0.0:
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
        self,
        m: int,
        raw_spreads: ArrayLike | None,
        u1: ArrayLike | None,
        u2: ArrayLike | None,
        val_raw_spreads: ArrayLike | None,
        val_u1: ArrayLike | None,
        val_u2: ArrayLike | None,
    ) -> tuple[FloatArray, FloatArray | None, float | None, float | None]:
        val_sp = (
            None
            if val_raw_spreads is None
            else as_finite_1d(val_raw_spreads, "val_raw_spreads", non_negative=True)
        )
        if raw_spreads is not None:
            if any(x is not None for x in (u1, u2, val_u1, val_u2)):
                raise ValueError("Pass either raw_spreads or (u1, u2), not both.")
            spreads = as_finite_1d(raw_spreads, "raw_spreads", non_negative=True)
            if spreads.size != m:
                raise ValueError(f"raw_spreads length ({spreads.size}) != pred_returns length ({m}).")
            return spreads, val_sp, None, None
        if u1 is None or u2 is None:
            raise ValueError("Must provide either raw_spreads or both u1 and u2.")
        u1_arr = as_finite_1d(u1, "u1", non_negative=True)
        u2_arr = as_finite_1d(u2, "u2", non_negative=True)
        if u1_arr.size != m or u2_arr.size != m or (val_u1 is None) != (val_u2 is None):
            raise ValueError("u1/u2 must align with pred_returns and val_u1/val_u2 must be paired.")
        if val_u1 is not None and val_u2 is not None:
            if val_sp is not None:
                raise ValueError("Pass either val_raw_spreads or (val_u1, val_u2), not both.")
            vu1 = as_finite_1d(val_u1, "val_u1", non_negative=True)
            vu2 = as_finite_1d(val_u2, "val_u2", non_negative=True)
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
    ) -> tuple[int, FloatArray, list[NDArray[np.intp]], bool]:
        m = preds.size
        if bin_edges is not None:
            edges: FloatArray = np.asarray(bin_edges, dtype=np.float64).reshape(-1)
            if (edges.size > 0 and not np.all(np.isfinite(edges))) or (
                edges.size > 1 and np.any(np.diff(edges) < 0.0)
            ):
                raise ValueError("bin_edges must be finite and sorted in non-decreasing order.")
            num_strata = int(edges.size + 1)
            groups = [np.flatnonzero(np.searchsorted(edges, preds, side="left") == g) for g in range(num_strata)]
            if len(groups) > 1 and any(
                g.size == 0 or (m >= self.min_stratum_size and g.size < self.min_stratum_size) for g in groups
            ):
                num_strata = self._select_stratum_count(m)
                groups = list(np.array_split(np.argsort(preds, kind="mergesort"), num_strata))
                edges = np.array([preds[g[-1]] for g in groups[:-1]], dtype=np.float64)
                return num_strata, edges, groups, num_strata > 1
            return num_strata, edges, groups, False
        num_strata = self._select_stratum_count(m)
        if val_preds is not None and num_strata > 1:
            val_edges = np.quantile(val_preds, np.linspace(0.0, 1.0, num_strata + 1)[1:-1]).astype(np.float64)
            val_groups = [np.flatnonzero(np.searchsorted(val_edges, preds, side="left") == g) for g in range(num_strata)]
            if all(g.size >= self.min_stratum_size for g in val_groups):
                return num_strata, val_edges, val_groups, False
        groups = list(np.array_split(np.argsort(preds, kind="mergesort"), num_strata))
        return num_strata, np.array([preds[g[-1]] for g in groups[:-1]], dtype=np.float64), groups, num_strata > 1

    def _fit_stratum_scales(
        self,
        sorted_scores: tuple[FloatArray, ...],
        *,
        apply_pac: bool,
        signed_residuals: bool,
    ) -> tuple[FloatArray, FloatArray | None, FloatArray | None]:
        n_groups = len(sorted_scores)
        if signed_residuals:
            alpha_tail = 0.5 * self.alpha
            dg_tail = 0.5 * (self.delta / n_groups) if (apply_pac and self.delta is not None) else None
            lo_list: list[float] = []
            hi_list: list[float] = []
            for sg in sorted_scores:
                m_g = sg.size
                if dg_tail is not None:
                    idx = _pac_order_index(m_g, alpha_tail, dg_tail)
                    hi_list.append(math.inf if idx is None else float(sg[idx]))
                    lo_list.append(math.inf if idx is None else float(-sg[m_g - 1 - idx]))
                else:
                    k = math.ceil((m_g + 1) * (1.0 - alpha_tail))
                    hi_list.append(math.inf if k > m_g else float(sg[k - 1]))
                    lo_list.append(math.inf if k > m_g else float(-sg[m_g - k]))
            scales_lower = np.asarray(lo_list, dtype=np.float64)
            scales_upper = np.asarray(hi_list, dtype=np.float64)
            scales = np.maximum(scales_lower, scales_upper)
            scales_lower.setflags(write=False)
            scales_upper.setflags(write=False)
            scales.setflags(write=False)
            return scales, scales_lower, scales_upper

        dg = (self.delta / n_groups) if (apply_pac and self.delta is not None) else None
        s_list: list[float] = []
        for sg in sorted_scores:
            m_g = sg.size
            if dg is not None:
                idx = _pac_order_index(m_g, self.alpha, dg)
                s_list.append(math.inf if idx is None else float(sg[idx]))
            else:
                k = math.ceil((m_g + 1) * (1.0 - self.alpha))
                s_list.append(math.inf if k > m_g else float(sg[k - 1]))
        scales = np.asarray(s_list, dtype=np.float64)
        scales.setflags(write=False)
        return scales, None, None

    def fit_horizon(
        self,
        horizon: int,
        pred_returns: ArrayLike,
        target_returns: ArrayLike,
        raw_spreads: ArrayLike | None = None,
        *,
        u1: ArrayLike | None = None,
        u2: ArrayLike | None = None,
        unit_ids: Sequence[Hashable] | None = None,
        val_pred_returns: ArrayLike | None = None,
        val_raw_spreads: ArrayLike | None = None,
        val_u1: ArrayLike | None = None,
        val_u2: ArrayLike | None = None,
        val_unit_ids: Sequence[Hashable] | None = None,
        allow_duplicate_units: bool = False,
        use_pac: bool | None = None,
        spread_floor: float | None = None,
        bin_edges: ArrayLike | None = None,
        signed_residuals: bool = False,
    ) -> MondrianTable:
        """Fit a Mondrian conformal table for ``horizon`` with strict unit and split isolation."""
        reject_guarded(
            horizon,
            pred_returns,
            target_returns,
            raw_spreads,
            u1,
            u2,
            unit_ids,
            val_pred_returns,
            val_raw_spreads,
            val_u1,
            val_u2,
            val_unit_ids,
            spread_floor,
            bin_edges,
            signed_residuals,
            context="fit_horizon",
        )
        h_int = as_non_bool_int(horizon, "horizon", minimum=1)
        if signed_residuals and self.alpha >= 0.5:
            raise ValueError(
                f"signed_residuals=True requires alpha < 0.5 to prevent inverted intervals; got alpha={self.alpha!r}."
            )
        if use_pac is True and self.delta is None:
            raise ValueError("use_pac=True requires delta to be set (not None).")
        apply_pac = (self.delta is not None) if use_pac is None else bool(use_pac)
        preds = as_finite_1d(pred_returns, "pred_returns")
        targets = as_finite_1d(target_returns, "target_returns")
        if preds.size != targets.size:
            raise ValueError(f"Mismatched lengths: pred_returns={preds.size}, target_returns={targets.size}.")
        m = preds.size

        cal_uid_set: frozenset[Hashable] = frozenset()
        if unit_ids is not None:
            cal_ids, cal_uid_set = check_disjoint_units(
                unit_ids, allow_duplicates=allow_duplicate_units, context=f"fit_horizon(h={h_int})"
            )
            if len(cal_ids) != m:
                raise ValueError(f"unit_ids length ({len(cal_ids)}) != pred_returns length ({m}).")
        val_uid_set: frozenset[Hashable] = frozenset()
        val_ids: tuple[Hashable, ...] = ()
        if val_unit_ids is not None:
            val_ids, val_uid_set = check_disjoint_units(
                val_unit_ids,
                seen_units=cal_uid_set if unit_ids is not None else None,
                allow_duplicates=allow_duplicate_units,
                context=f"fit_horizon_val(h={h_int})",
            )

        spreads, val_sp, u1_scale, u2_scale = self._resolve_spreads(
            m, raw_spreads, u1, u2, val_raw_spreads, val_u1, val_u2
        )
        val_preds = None if val_pred_returns is None else as_finite_1d(val_pred_returns, "val_pred_returns")
        if val_unit_ids is not None:
            for v_name, v_arr in (("val_pred_returns", val_preds), ("val_spreads", val_sp)):
                if v_arr is not None and len(val_ids) != v_arr.size:
                    raise ValueError(f"val_unit_ids length ({len(val_ids)}) != {v_name} length ({v_arr.size}).")
        if spread_floor is not None:
            resolved_floor = max(as_finite_float(spread_floor, "spread_floor", non_negative=True), 1e-6)
        else:
            resolved_floor = max(
                float(np.quantile(val_sp if val_sp is not None else spreads, self.floor_quantile)), 1e-6
            )

        eff_spreads = np.maximum(spreads, resolved_floor)
        num_strata, edges, groups, edges_fitted_on_cal = self._resolve_strata(preds, val_preds, bin_edges)

        cal_fitted_aux: list[str] = []
        if edges_fitted_on_cal:
            cal_fitted_aux.append("bin_edges")
        if spread_floor is None and val_sp is None:
            cal_fitted_aux.append("spread_floor")
        if u1 is not None and val_u1 is None:
            cal_fitted_aux.append("u1/u2 scales")
        if cal_fitted_aux:
            warnings.warn(
                f"MondrianHorizonCalibrator.fit_horizon fitted {', '.join(cal_fitted_aux)} on the "
                "calibration split; exact finite-sample PAC exchangeability requires separate "
                "val_pred_returns/val_raw_spreads (or explicit bin_edges/spread_floor).",
                UserWarning,
                stacklevel=2,
            )

        residuals_for_scores = (
            (targets - preds) / eff_spreads if signed_residuals else np.abs(preds - targets) / eff_spreads
        )
        cal_scores_list: list[FloatArray] = []
        for g in groups:
            sg = np.sort(residuals_for_scores[g]).astype(np.float64, copy=False)
            sg.setflags(write=False)
            cal_scores_list.append(sg)
        cal_scores_tuple = tuple(cal_scores_list)
        scales, scales_lower, scales_upper = self._fit_stratum_scales(
            cal_scores_tuple,
            apply_pac=apply_pac,
            signed_residuals=signed_residuals,
        )

        edges.setflags(write=False)
        cal_spreads = np.empty_like(spreads)
        for g_idx, g in enumerate(groups):
            cal_spreads[g] = scales[g_idx] * eff_spreads[g]
        finite_cal = cal_spreads[np.isfinite(cal_spreads)]
        u_max = float(np.quantile(finite_cal, self.u_max_quantile)) if finite_cal.size else math.inf
        table = MondrianTable(
            horizon=h_int,
            alpha=self.alpha,
            delta=self.delta if apply_pac else None,
            num_strata=num_strata,
            bin_edges=edges,
            scales=scales,
            stratum_counts=tuple(int(g.size) for g in groups),
            spread_floor=resolved_floor,
            u_max=u_max,
            u1_scale=u1_scale,
            u2_scale=u2_scale,
            cal_scores=cal_scores_tuple,
            asymmetric=bool(signed_residuals),
            scales_lower=scales_lower,
            scales_upper=scales_upper,
        )
        self._tables[h_int], self.fitted_unit_ids_[h_int] = table, cal_uid_set | val_uid_set
        return table

    def scale(
        self,
        horizon: int,
        pred_returns: ArrayLike,
        raw_spreads: ArrayLike,
        *,
        unit_ids: Sequence[Hashable] | None = None,
        allow_overlapping_units: bool = False,
    ) -> FloatArray:
        """Compute calibrated interval half-widths for ``horizon``."""
        reject_guarded(horizon, pred_returns, raw_spreads, unit_ids, context="MondrianHorizonCalibrator.scale")
        table = self.get_table(horizon)
        preds = as_finite_1d(pred_returns, "pred_returns")
        self._check_test_units(horizon, preds.size, unit_ids, allow_overlapping_units)
        return table.scale(preds, raw_spreads)

    def predict_interval(
        self,
        horizon: int,
        pred_returns: ArrayLike,
        raw_spreads: ArrayLike,
        *,
        unit_ids: Sequence[Hashable] | None = None,
        allow_overlapping_units: bool = False,
    ) -> tuple[FloatArray, FloatArray]:
        """Return calibrated ``(lower, upper)`` prediction intervals for ``horizon``."""
        reject_guarded(horizon, pred_returns, raw_spreads, unit_ids, context="predict_interval")
        table = self.get_table(horizon)
        preds = as_finite_1d(pred_returns, "pred_returns")
        self._check_test_units(horizon, preds.size, unit_ids, allow_overlapping_units)
        lo_w, hi_w = table.scale_bounds(preds, raw_spreads)
        return np.asarray(preds - lo_w, dtype=np.float64), np.asarray(preds + hi_w, dtype=np.float64)

    def stratum_coverage(
        self,
        horizon: int,
        pred_returns: ArrayLike,
        target_returns: ArrayLike,
        raw_spreads: ArrayLike,
        *,
        unit_ids: Sequence[Hashable] | None = None,
        allow_overlapping_units: bool = False,
    ) -> dict[int, float]:
        """Evaluate empirical per-stratum coverage on a disjoint test split."""
        reject_guarded(horizon, pred_returns, target_returns, raw_spreads, unit_ids, context="stratum_coverage")
        table = self.get_table(horizon)
        preds = as_finite_1d(pred_returns, "pred_returns")
        targets = as_finite_1d(target_returns, "target_returns")
        if preds.size != targets.size:
            raise ValueError(f"Mismatched lengths: pred_returns={preds.size}, target_returns={targets.size}.")
        self._check_test_units(horizon, preds.size, unit_ids, allow_overlapping_units)
        lo_w, hi_w = table.scale_bounds(preds, raw_spreads)
        covered = (targets >= preds - lo_w) & (targets <= preds + hi_w)
        strata = table.stratum_index(preds)
        return {g: float(np.mean(covered[strata == g])) for g in range(table.num_strata) if np.any(strata == g)}

    def to_dict(self, *, include_unit_ids: bool = False) -> dict[str, Any]:
        """Serialize full multi-horizon calibrator state to JSON-safe Python primitives."""
        payload: dict[str, Any] = {
            "schema_version": 1,
            "n_strata": int(self.n_strata),
            "alpha": _enc(self.alpha),
            "delta": None if self.delta is None else _enc(self.delta),
            "min_stratum_size": int(self.min_stratum_size),
            "fallback_strata": int(self.fallback_strata),
            "floor_quantile": _enc(self.floor_quantile),
            "u_max_quantile": _enc(self.u_max_quantile),
            "tables": {str(h): tbl.to_dict() for h, tbl in sorted(self._tables.items())},
            "latest_uncertainty_scales": (
                None
                if self._latest_uncertainty_scales is None
                else [_enc(self._latest_uncertainty_scales[0]), _enc(self._latest_uncertainty_scales[1])]
            ),
        }
        if include_unit_ids:
            payload["fitted_unit_ids"] = {
                str(h): [
                    _validate_json_unit_id(u) for u in sorted(uids, key=lambda x: (type(x).__name__, str(x)))
                ]
                for h, uids in sorted(self.fitted_unit_ids_.items())
            }
            payload["seen_scale_units"] = [
                _validate_json_unit_id(u)
                for u in sorted(self._seen_scale_units, key=lambda x: (type(x).__name__, str(x)))
            ]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MondrianHorizonCalibrator:
        """Reconstruct a MondrianHorizonCalibrator from ``to_dict()``."""
        schema_version = data.get("schema_version", 1)
        if isinstance(schema_version, bool) or schema_version != 1:
            raise ValueError(f"Unsupported MondrianHorizonCalibrator schema_version: {schema_version!r}.")
        delta_raw = data.get("delta")
        cal = cls(
            n_strata=int(data["n_strata"]),
            alpha=_dec(data["alpha"]),
            delta=None if delta_raw is None else _dec(delta_raw),
            min_stratum_size=int(data["min_stratum_size"]),
            fallback_strata=int(data["fallback_strata"]),
            floor_quantile=_dec(data["floor_quantile"]),
            u_max_quantile=_dec(data["u_max_quantile"]),
        )
        tables_raw = data.get("tables", {})
        for h_key, tbl_data in tables_raw.items():
            h_int = int(h_key)
            cal._tables[h_int] = MondrianTable.from_dict(tbl_data)
        latest = data.get("latest_uncertainty_scales")
        if latest is not None:
            cal._latest_uncertainty_scales = (_dec(latest[0]), _dec(latest[1]))
        fitted_uids_raw = data.get("fitted_unit_ids")
        if fitted_uids_raw is not None:
            cal.fitted_unit_ids_ = {int(h): frozenset(uids) for h, uids in fitted_uids_raw.items()}
        else:
            cal.fitted_unit_ids_ = {h: frozenset() for h in cal._tables}
        seen_raw = data.get("seen_scale_units")
        if seen_raw is not None:
            cal._seen_scale_units = set(seen_raw)
        return cal


__all__ = ["MondrianHorizonCalibrator", "MondrianTable", "pac_beta_binomial_quantile"]
