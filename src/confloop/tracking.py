"""Delayed-feedback periodic conformal tracking and matched clock controls."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import (
    LeakageError,
    as_finite_float,
    as_non_bool_int,
    check_chronological_timestamps,
    extract_datetime_ns,
    reject_guarded,
    validate_probability,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
_GRANULARITIES: tuple[str, ...] = ("flat", "phase_coarse", "phase", "phase_wkday")
_CLOCK_MODES: dict[str, str] = {
    "coarse": "coarse",
    "t": "T",
    "week_phase_2t": "week_phase_2T",
    "weekphase 2t": "week_phase_2T",
    "weekphase_2t": "week_phase_2T",
}


def _scores(values: ArrayLike, name: str) -> FloatArray:
    reject_guarded(values, context=name)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-empty, finite, and non-negative.")
    return arr


def _bins(values: ArrayLike, n: int, upper: int, name: str) -> IntArray:
    reject_guarded(values, context=name)
    arr = np.asarray(values)
    if arr.shape != (n,) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be a 1D integer array of length {n}.")
    out = arr.astype(np.int64, copy=False)
    if np.any((out < 0) | (out >= upper)):
        raise ValueError(f"{name} entries must lie in [0, {upper - 1}].")
    return out


def _parse_scalar_ts(value: float | int | np.datetime64, name: str) -> tuple[int | float, bool]:
    reject_guarded(value, context=name)
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric or datetime64, not bool.")
    ns_arr = extract_datetime_ns(value, name=name)
    if ns_arr is not None:
        if ns_arr.ndim != 0:
            raise ValueError(f"{name} must be a scalar datetime64.")
        return int(ns_arr.item()), True
    return as_finite_float(value, name), False


def _parse_horizon(horizon: int | np.timedelta64, *, is_datetime: bool) -> int:
    reject_guarded(horizon, context="horizon")
    if isinstance(horizon, np.timedelta64):
        if not is_datetime:
            raise ValueError("np.timedelta64 horizon requires datetime64 timestamps.")
        if np.isnat(horizon):
            raise ValueError("horizon timedelta64 cannot be NaT.")
        h_ns = int(np.asarray(horizon, dtype="timedelta64[ns]").view(np.int64))
        if h_ns < 1:
            raise ValueError(f"horizon must be >= 1 ns; got {horizon!r}.")
        return h_ns
    return as_non_bool_int(horizon, "horizon", minimum=1)


def _split_q(values: FloatArray, alpha: float) -> FloatArray:
    buf = values.copy()
    k = min(max(math.ceil((buf.shape[0] + 1) * (1.0 - alpha)), 1), buf.shape[0]) - 1
    buf.partition(k, axis=0)
    return np.array(buf[k], dtype=np.float64, copy=True)


def _shrunk_log_scales(log_r: FloatArray, bins: IntArray, n_bins: int, prior: FloatArray, lam: float) -> FloatArray:
    counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    prior_b = prior if prior.ndim > log_r.ndim - 1 else np.broadcast_to(prior, (n_bins, *log_r.shape[1:]))
    if log_r.ndim == 1:
        sums = np.bincount(bins, weights=log_r, minlength=n_bins)
        denom = np.where(counts > 0.0, counts + lam, 1.0)
        return np.asarray(np.where(counts > 0.0, (sums + lam * prior_b) / denom, prior_b), dtype=np.float64)
    sums_nd = np.zeros((n_bins, *log_r.shape[1:]), dtype=np.float64)
    np.add.at(sums_nd, bins, log_r)
    c_view = counts.reshape((n_bins, *((1,) * (log_r.ndim - 1))))
    denom_nd = np.where(c_view > 0.0, c_view + lam, 1.0)
    return np.asarray(np.where(c_view > 0.0, (sums_nd + lam * prior_b) / denom_nd, prior_b), dtype=np.float64)


def _nested_table(scores: FloatArray, bins: IntArray, n_bins: int, alpha: float, fb: FloatArray | None = None) -> FloatArray:
    minimum, g_q, counts = max(5, math.ceil(1.0 / alpha)), _split_q(scores, alpha), np.bincount(bins, minlength=n_bins)
    groups = np.split(np.argsort(bins, kind="stable"), np.cumsum(counts[:-1])) if n_bins > 1 else [np.arange(scores.shape[0])]
    return np.stack(
        [
            _split_q(scores[idx], alpha) if int(idx.size) >= minimum else (fb[b % fb.shape[0]] if fb is not None else g_q)
            for b, idx in enumerate(groups)
        ],
        axis=0,
    )


def weighted_conformal_quantile(
    scores: ArrayLike,
    weights: ArrayLike,
    alpha: float,
    *,
    test_weight: ArrayLike | float | None = None,
    cap_at_max: bool = False,
) -> FloatArray | float:
    """Compute exact weighted split-conformal quantile (Barber et al., 2023).

    When ``test_weight`` is ``None``, defaults to ``1.0`` (the standard Barber et al., 2023
    test-point weight ``w_{n+1} = 1`` for calibration weights ``w_i in [0, 1]``).
    """
    reject_guarded(scores, weights, alpha, test_weight, context="weighted_conformal_quantile")
    alpha_f = validate_probability(alpha, "alpha")
    s_arr = np.asarray(scores, dtype=np.float64)
    if s_arr.ndim < 1 or s_arr.shape[0] == 0 or not np.all(np.isfinite(s_arr)):
        raise ValueError("scores must be non-empty and finite.")
    n, cell_shape = s_arr.shape[0], s_arr.shape[1:]
    n_cells = int(math.prod(cell_shape)) if cell_shape else 1
    w = np.asarray(weights, dtype=np.float64)
    single_query = w.ndim == 1
    w = w[None, :] if single_query else w
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] != n or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError(f"weights must be finite non-negative with shape ({n},) or (T, {n}).")
    sum_w, nq = w.sum(axis=1), w.shape[0]
    if np.any(sum_w <= 0.0):
        raise ValueError("Each query must have strictly positive calibration weight sum.")
    tw: FloatArray
    if test_weight is None:
        tw = np.ones(nq, dtype=np.float64)
    elif isinstance(test_weight, bool):
        raise ValueError("test_weight must be numeric, not bool.")
    else:
        tw_a = np.asarray(test_weight, dtype=np.float64)
        tw = np.full(nq, float(tw_a), dtype=np.float64) if tw_a.ndim == 0 else tw_a
        if tw.shape != (nq,) or not np.all(np.isfinite(tw)) or np.any(tw < 0.0):
            raise ValueError(f"test_weight must be finite non-negative scalar or shape ({nq},).")
    denom = sum_w + tw
    thr = max(0.0, 1.0 - alpha_f - max(1e-12, 32.0 * n * float(np.finfo(np.float64).eps)))
    s2d = s_arr.reshape(n, n_cells)
    ord2d = np.argsort(s2d, axis=0, kind="mergesort")
    srt2d, out = np.take_along_axis(s2d, ord2d, axis=0), np.empty((nq, n_cells), dtype=np.float64)
    if n_cells == 1:
        ord1d = ord2d[:, 0]
        srt1d = srt2d[:, 0]
        chunk_rows = max(1, min(nq, 125_000 // max(1, n)))
        buf = np.empty((chunk_rows, n), dtype=np.float64)
        row_thr = thr * denom
        fallback_val = float(srt1d[-1]) if cap_at_max else math.inf
        last_idx = n - 1
        for start in range(0, nq, chunk_rows):
            end = min(nq, start + chunk_rows)
            rows = end - start
            chunk = buf[:rows]
            np.take(w[start:end], ord1d, axis=1, out=chunk)
            np.cumsum(chunk, axis=1, out=chunk)
            thr_slice = row_thr[start:end].tolist()
            idx = np.fromiter(
                (chunk[r].searchsorted(thr_slice[r], side="left") for r in range(rows)),
                dtype=np.intp,
                count=rows,
            )
            np.minimum(idx, last_idx, out=idx)
            out[start:end, 0] = np.where(sum_w[start:end] < row_thr[start:end], fallback_val, srt1d[idx])
    else:
        norm_w = w / denom[:, None]
        col_idx = np.arange(n_cells)
        for q_idx in range(nq):
            if float(np.sum(norm_w[q_idx])) < thr:
                out[q_idx] = srt2d[-1] if cap_at_max else math.inf
            else:
                ge = np.cumsum(norm_w[q_idx][ord2d], axis=0) >= thr
                out[q_idx] = srt2d[np.where(ge[-1], np.argmax(ge, axis=0), n - 1), col_idx]
    shaped = out.reshape((nq, *cell_shape))
    return (float(shaped[0]) if not cell_shape else shaped[0]) if single_query else shaped


class _PhaseBase:
    def __init__(self, alpha: float, period: int, coarse_groups: int) -> None:
        self.alpha = validate_probability(alpha, "alpha")
        self.period = as_non_bool_int(period, "period", minimum=1)
        self.coarse_groups = as_non_bool_int(coarse_groups, "coarse_groups", minimum=1)
        self.phase_map_ = np.arange(self.period, dtype=np.int64) * self.coarse_groups // self.period

    def _bin_ids(self, gran: str, phases: IntArray, wkday: IntArray | None) -> tuple[IntArray, int]:
        if gran == "flat":
            return np.zeros(phases.shape[0], dtype=np.int64), 1
        if gran == "phase_coarse":
            return self.phase_map_[phases], self.coarse_groups
        if gran == "phase":
            return phases, self.period
        if wkday is None:
            raise ValueError("wkday_phases required for granularity='phase_wkday'.")
        return wkday, 2 * self.period

    def _fit_table(self, gran: str, scores: FloatArray, phases: IntArray, wkday: IntArray | None) -> FloatArray:
        if gran in ("flat", "phase_coarse"):
            bins, n_bins = self._bin_ids(gran, phases, wkday)
            return _nested_table(scores, bins, n_bins, self.alpha)
        diurnal = _nested_table(scores, phases, self.period, self.alpha)
        return diurnal if gran == "phase" else _nested_table(scores, self._bin_ids(gran, phases, wkday)[0], 2 * self.period, self.alpha, diurnal)

    def _eval_table(self, gran: str, table: FloatArray, phases: IntArray, wkday: IntArray | None) -> FloatArray:
        if gran == "flat":
            return np.broadcast_to(table[0], (phases.shape[0], *table.shape[1:])).astype(np.float64, copy=True)
        return np.asarray(table[self._bin_ids(gran, phases, wkday)[0]], dtype=np.float64)

    def _predict_hw(
        self, gran: str | None, table: FloatArray | None, phases: ArrayLike, wkday_phases: ArrayLike | None, msg: str
    ) -> FloatArray:
        if table is None or gran is None:
            raise RuntimeError("Call fit() before half_widths().")
        reject_guarded(phases, wkday_phases, context="half_widths")
        p_arr = np.asarray(phases)
        p = _bins(p_arr, p_arr.shape[0] if p_arr.ndim == 1 else -1, self.period, "phases")
        wk = _bins(wkday_phases, p.shape[0], 2 * self.period, "wkday_phases") if (gran == "phase_wkday" and wkday_phases is not None) else None
        if gran == "phase_wkday" and wk is None:
            raise ValueError(msg)
        return self._eval_table(gran, table, p, wk)

    def _prep(
        self, res: ArrayLike, ph: ArrayLike, wk: ArrayLike | None, ts: ArrayLike | None, tag: str
    ) -> tuple[FloatArray, IntArray, IntArray | None, FloatArray | None, IntArray | None]:
        r = _scores(res, f"{tag}_residuals")
        n = r.shape[0]
        p = _bins(ph, n, self.period, f"{tag}_phases")
        w = _bins(wk, n, 2 * self.period, f"{tag}_wkday_phases") if wk is not None else None
        if ts is None:
            return r, p, w, None, None
        ts_arr = check_chronological_timestamps(ts, strictly_increasing=True, name=f"{tag}_timestamps")
        ts_ns = extract_datetime_ns(ts, name=f"{tag}_timestamps")
        if ts_arr.size != n:
            raise ValueError(f"{tag}_timestamps length must match sample count {n}.")
        return r, p, w, ts_arr, ts_ns


class DelayBlockTracker(_PhaseBase):
    """Delayed-feedback unclipped quantile-space tracker (Phase-ACI+)."""

    selected_granularity_: str | None
    scales_: FloatArray | None
    norm_quantile_: FloatArray | None
    last_diagnostics_: dict[str, Any] | None
    dropped_pending_count_: int
    _fit_ts_is_datetime: bool | None
    _fit_max_ts: float | None
    _fit_max_ts_ns: int | None
    _online_is_datetime: bool | None
    _fixed_dt_min: float | None
    _last_step_ts: int | float | None
    _dt_min_seen: int | float | None
    _q_trk: FloatArray | None

    def __init__(
        self,
        alpha: float = 0.10,
        period: int = 24,
        coarse_groups: int = 5,
        *,
        granularity: str = "auto",
        eta_blk: float = 0.30,
        normalize_by_delay: bool = True,
        scale_shrinkage: float = 2.0,
        scale_floor: float = 2e-3,
        gamma_floor: float = 1e-3,
        max_pending: int | None = None,
        timestamp_tol: float = 0.0,
    ) -> None:
        reject_guarded(
            alpha,
            period,
            coarse_groups,
            granularity,
            eta_blk,
            normalize_by_delay,
            scale_shrinkage,
            scale_floor,
            gamma_floor,
            max_pending,
            timestamp_tol,
            context="DelayBlockTracker",
        )
        super().__init__(alpha, period, coarse_groups)
        if granularity != "auto" and granularity not in _GRANULARITIES:
            raise ValueError(f"Unknown granularity {granularity!r}.")
        self.granularity = granularity
        self.normalize_by_delay = bool(normalize_by_delay)
        self.eta_blk = as_finite_float(eta_blk, "eta_blk", non_negative=True)
        self.scale_shrinkage = as_finite_float(scale_shrinkage, "scale_shrinkage", non_negative=True)
        self.scale_floor = as_finite_float(scale_floor, "scale_floor", non_negative=True)
        self.gamma_floor = as_finite_float(gamma_floor, "gamma_floor", non_negative=True)
        if self.scale_floor <= 0.0 or self.gamma_floor <= 0.0:
            raise ValueError("Require scale_floor > 0 and gamma_floor > 0.")
        self.max_pending = None if max_pending is None else as_non_bool_int(max_pending, "max_pending", minimum=1)
        self.timestamp_tol = as_finite_float(timestamp_tol, "timestamp_tol", non_negative=True)
        self.granularity_val_scores_: dict[str, float] = {}
        self._cell_shape: tuple[int, ...] = ()
        self._pending: dict[int | float, tuple[int, FloatArray]] = {}
        self.dropped_pending_count_ = 0
        self.selected_granularity_ = self.scales_ = self.norm_quantile_ = self.last_diagnostics_ = None
        self._fit_ts_is_datetime = self._fit_max_ts = self._fit_max_ts_ns = None
        self._online_is_datetime = self._fixed_dt_min = self._last_step_ts = self._dt_min_seen = self._q_trk = None

    def _fit_geom_scales(self, res: FloatArray, gran: str, phases: IntArray, wkday: IntArray | None) -> FloatArray:
        pos = res[res > 0.0]
        log_r = np.log(np.maximum(res, float(np.quantile(pos, 0.01)) if pos.size > 0 else 1e-8))
        l_glob, lam = log_r.mean(axis=0, dtype=np.float64), self.scale_shrinkage
        if gran == "flat":
            return np.asarray(np.maximum(np.exp(l_glob), self.scale_floor)[None, ...], dtype=np.float64)
        if gran == "phase_wkday":
            assert wkday is not None
            ld = _shrunk_log_scales(log_r, wkday % self.period, self.period, l_glob, lam)
            return np.asarray(
                np.maximum(np.exp(_shrunk_log_scales(log_r, wkday, 2 * self.period, np.concatenate([ld, ld]), lam)), self.scale_floor),
                dtype=np.float64,
            )
        bins, n_bins = self._bin_ids(gran, phases, wkday)
        return np.asarray(np.maximum(np.exp(_shrunk_log_scales(log_r, bins, n_bins, l_glob, lam)), self.scale_floor), dtype=np.float64)

    def _require_cal(self) -> tuple[FloatArray, FloatArray, str]:
        if self.scales_ is None or self.norm_quantile_ is None or self.selected_granularity_ is None:
            raise RuntimeError("Call fit_scale() and calibrate() first.")
        return self.scales_, self.norm_quantile_, self.selected_granularity_

    def _delay_gamma(self, h_val: int, dt_min: float, use_norm: bool, eta: float, q0: FloatArray) -> tuple[int, FloatArray]:
        dc = max(1, math.ceil(float(h_val) / dt_min)) if use_norm else 1
        return dc, (eta / float(dc)) * np.maximum(q0, self.gamma_floor)

    def fit_scale(
        self,
        fit_residuals: ArrayLike,
        fit_phases: ArrayLike,
        *,
        fit_wkday_phases: ArrayLike | None = None,
        fit_timestamps: ArrayLike | None = None,
    ) -> DelayBlockTracker:
        """Fit shrunk floored geometric phase scales strictly on D_fit."""
        r_fit, p_fit, wk_fit, ts, ts_ns = self._prep(fit_residuals, fit_phases, fit_wkday_phases, fit_timestamps, "fit")
        if ts_ns is not None:
            self._fit_ts_is_datetime = True
            self._fit_max_ts_ns = int(ts_ns[-1])
            self._fit_max_ts = None
        elif ts is not None:
            self._fit_ts_is_datetime = False
            self._fit_max_ts = float(ts[-1])
            self._fit_max_ts_ns = None
        else:
            self._fit_ts_is_datetime = None
            self._fit_max_ts = None
            self._fit_max_ts_ns = None
        self.granularity_val_scores_ = {}
        if self.granularity == "auto":
            n = r_fit.shape[0]
            if n < 4:
                raise ValueError(f"Need >= 4 fit samples for auto granularity selection; got {n}.")
            mid = n // 2
            wk1, wk2 = (wk_fit[:mid], wk_fit[mid:]) if wk_fit is not None else (None, None)
            chosen, best_loss = "flat", math.inf
            for g in (_GRANULARITIES if wk_fit is not None else _GRANULARITIES[:-1]):
                sc = self._fit_geom_scales(r_fit[:mid], g, p_fit[:mid], wk1)
                hw = sc[self._bin_ids(g, p_fit[mid:], wk2)[0]] * _split_q(r_fit[:mid] / sc[self._bin_ids(g, p_fit[:mid], wk1)[0]], self.alpha)
                loss = float(np.mean(2.0 * hw + (2.0 / self.alpha) * np.maximum(r_fit[mid:] - hw, 0.0), dtype=np.float64))
                self.granularity_val_scores_[g] = loss
                if loss < best_loss:
                    best_loss, chosen = loss, g
        else:
            chosen = self.granularity
        self.selected_granularity_, self.scales_ = chosen, self._fit_geom_scales(r_fit, chosen, p_fit, wk_fit)
        self._cell_shape, self.norm_quantile_ = tuple(r_fit.shape[1:]), None
        return self

    def calibrate(
        self,
        cal_residuals: ArrayLike,
        cal_phases: ArrayLike,
        *,
        cal_wkday_phases: ArrayLike | None = None,
        cal_timestamps: ArrayLike | None = None,
        alpha: float | None = None,
    ) -> DelayBlockTracker:
        """Calibrate initial normalized quantile q0 strictly on D_q."""
        if self.scales_ is None or self.selected_granularity_ is None:
            raise RuntimeError("Call fit_scale() before calibrate().")
        self.alpha = self.alpha if alpha is None else validate_probability(alpha, "alpha")
        r_cal, p_cal, wk_cal, ts, ts_ns = self._prep(cal_residuals, cal_phases, cal_wkday_phases, cal_timestamps, "cal")
        if tuple(r_cal.shape[1:]) != self._cell_shape:
            raise ValueError(f"cal_residuals trailing shape {r_cal.shape[1:]} != {self._cell_shape}.")
        if ts is not None:
            is_dt = ts_ns is not None
            if self._fit_ts_is_datetime is not None and is_dt != self._fit_ts_is_datetime:
                raise ValueError("Cannot mix datetime64 and numeric timestamps across fit_scale and calibrate.")
            if self._fit_ts_is_datetime is None:
                self._fit_ts_is_datetime = is_dt
            if is_dt:
                assert ts_ns is not None
                if self._fit_max_ts_ns is not None and self._fit_max_ts_ns >= int(ts_ns[0]):
                    raise LeakageError("fit_timestamps must strictly precede cal_timestamps.")
            elif self._fit_max_ts is not None and self._fit_max_ts >= float(ts[0]):
                raise LeakageError("fit_timestamps must strictly precede cal_timestamps.")
        self.norm_quantile_ = _split_q(r_cal / self.scales_[self._bin_ids(self.selected_granularity_, p_cal, wk_cal)[0]], self.alpha)
        self.reset_online()
        return self

    def track(
        self,
        test_scores: ArrayLike,
        test_phases: ArrayLike,
        origins: ArrayLike,
        horizon: int | np.timedelta64,
        *,
        test_wkday_phases: ArrayLike | None = None,
        eta_blk: float | None = None,
        normalize_by_delay: bool | None = None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Run offline delayed-feedback tracking over raw test nonconformity scores.

        When ``origins`` uses ``datetime64``, integer ``horizon`` values are interpreted as
        nanosecond steps (``>= 1``) and ``np.timedelta64`` values are converted to exact
        nanoseconds.
        """
        scales, q0, gran = self._require_cal()
        e_test, p_test, wk_test, orig, orig_ns = self._prep(test_scores, test_phases, test_wkday_phases, origins, "test")
        assert orig is not None
        if tuple(e_test.shape[1:]) != self._cell_shape:
            raise ValueError(f"test_scores trailing shape {e_test.shape[1:]} != {self._cell_shape}.")
        orig_is_dt = orig_ns is not None
        if self._fit_ts_is_datetime is not None and orig_is_dt != self._fit_ts_is_datetime:
            raise ValueError("Cannot mix datetime64 and numeric timestamps between calibration and track.")
        h_val = _parse_horizon(horizon, is_datetime=orig_is_dt)
        use_eta = self.eta_blk if eta_blk is None else as_finite_float(eta_blk, "eta_blk", non_negative=True)
        use_norm = self.normalize_by_delay if normalize_by_delay is None else bool(normalize_by_delay)
        scale_test = scales[self._bin_ids(gran, p_test, wk_test)[0]]
        norm_scores, n = e_test / scale_test, e_test.shape[0]
        if orig_ns is not None:
            dt_min = float(np.min(np.diff(orig_ns))) if n > 1 else 1.0
        else:
            dt_min = float(np.min(np.diff(orig))) if n > 1 else 1.0
        dc, gamma = self._delay_gamma(h_val, dt_min, use_norm, use_eta, q0)

        if self._cell_shape == ():
            q_val = float(q0)
            gamma_f = float(gamma)
            alpha_f = self.alpha
            q_min = q_val
            q_max = q_val
            n_neg = 0
            trk_miss = 0
            int_miss = 0
            norm_list: list[float] = norm_scores.tolist()
            orig_seq: list[int] | list[float] = orig_ns.tolist() if orig_ns is not None else orig.tolist()
            pending_s: deque[tuple[int, float]] = deque()
            norm_hw_list: list[float] = [0.0] * n
            for j in range(n):
                cur_o = orig_seq[j]
                while pending_s and orig_seq[pending_s[0][0]] + h_val <= cur_o:
                    q_val = q_val + gamma_f * (pending_s.popleft()[1] - alpha_f)
                if q_val < q_min:
                    q_min = q_val
                if q_val > q_max:
                    q_max = q_val
                if q_val < 0.0:
                    n_neg += 1
                hw_j = q_val if q_val > 0.0 else 0.0
                norm_hw_list[j] = hw_j
                ns_j = norm_list[j]
                err = 1.0 if ns_j > q_val else 0.0
                if err:
                    trk_miss += 1
                if ns_j > hw_j:
                    int_miss += 1
                pending_s.append((j, err))
            norm_hw = np.array(norm_hw_list, dtype=np.float64)
        else:
            q_trk, norm_hw = q0.copy(), np.empty_like(norm_scores, dtype=np.float64)
            orig_arr: NDArray[np.int64] | FloatArray = orig_ns if orig_ns is not None else orig
            pending: deque[tuple[int, FloatArray]] = deque()
            q_min, q_max, n_neg, trk_miss, int_miss = float(np.min(q_trk)), float(np.max(q_trk)), 0, 0, 0
            for j in range(n):
                cur_o_m = orig_arr[j]
                while pending and orig_arr[pending[0][0]] + h_val <= cur_o_m:
                    q_trk = q_trk + gamma * (pending.popleft()[1] - self.alpha)
                q_min = min(q_min, float(np.min(q_trk)))
                q_max = max(q_max, float(np.max(q_trk)))
                n_neg += int(np.sum(q_trk < 0.0))
                norm_hw[j] = np.maximum(0.0, q_trk)
                err_trk = norm_scores[j] > q_trk
                trk_miss += int(np.sum(err_trk))
                int_miss += int(np.sum(norm_scores[j] > norm_hw[j]))
                pending.append((j, err_trk.astype(np.float64)))

        self.last_diagnostics_ = {
            "eta_blk": use_eta,
            "delay_count": dc,
            "eff_eta": use_eta / float(dc),
            "normalize_by_delay": use_norm,
            "q_min": q_min,
            "q_max": q_max,
            "n_neg_tracker": n_neg,
            "selected_granularity": gran,
            "tracker_cov": 1.0 - trk_miss / float(norm_scores.size),
            "interval_cov": 1.0 - int_miss / float(norm_scores.size),
            "dropped_pending_count": self.dropped_pending_count_,
        }
        return scale_test * norm_hw, self.last_diagnostics_

    def reset_online(self, *, dt_min: float | int | np.timedelta64 | None = None) -> None:
        """Reset online causal state after calibration."""
        _, q0, _ = self._require_cal()
        self._online_is_datetime = self._fit_ts_is_datetime
        if dt_min is None:
            self._fixed_dt_min = None
        else:
            reject_guarded(dt_min, context="dt_min")
            if isinstance(dt_min, np.timedelta64):
                if self._online_is_datetime is False:
                    raise ValueError("np.timedelta64 dt_min cannot be used with numeric timestamps.")
                if np.isnat(dt_min):
                    raise ValueError("dt_min timedelta64 cannot be NaT.")
                dt_ns = int(np.asarray(dt_min, dtype="timedelta64[ns]").view(np.int64))
                if dt_ns <= 0:
                    raise ValueError("dt_min must be strictly positive.")
                self._fixed_dt_min = float(dt_ns)
            else:
                val = as_finite_float(dt_min, "dt_min", non_negative=True)
                if val <= 0.0:
                    raise ValueError("dt_min must be strictly positive.")
                self._fixed_dt_min = val
        self._last_step_ts = None
        self._dt_min_seen = None
        self._pending = {}
        self._q_trk = q0.copy()
        self.dropped_pending_count_ = 0

    def expire_before(self, cutoff_timestamp: float | int | np.datetime64) -> int:
        """Drop unresolved pending origins strictly older than ``cutoff_timestamp``."""
        self._require_cal()
        cutoff_val, is_dt = _parse_scalar_ts(cutoff_timestamp, "cutoff_timestamp")
        if self._online_is_datetime is not None and is_dt != self._online_is_datetime:
            raise ValueError("Cannot mix datetime64 and numeric timestamps.")
        stale_keys = [k for k in self._pending if k < cutoff_val]
        for k in stale_keys:
            del self._pending[k]
        n_dropped = len(stale_keys)
        self.dropped_pending_count_ += n_dropped
        return n_dropped

    def step(
        self,
        timestamp: float | int | np.datetime64,
        phase: int,
        *,
        wkday_phase: int | None = None,
    ) -> FloatArray | float:
        """Emit current interval half-width at timestamp and enqueue origin for delayed feedback."""
        scales, _, gran = self._require_cal()
        assert self._q_trk is not None
        ts_val, is_dt = _parse_scalar_ts(timestamp, "timestamp")
        if self._online_is_datetime is not None and is_dt != self._online_is_datetime:
            raise ValueError("Cannot mix datetime64 and numeric timestamps.")
        wk = _bins([wkday_phase], 1, 2 * self.period, "wkday_phase") if wkday_phase is not None else None
        bin_id = int(self._bin_ids(gran, _bins([phase], 1, self.period, "phase"), wk)[0][0])
        if self._last_step_ts is not None:
            if ts_val <= self._last_step_ts:
                raise ValueError(f"step timestamp {timestamp!r} must strictly exceed last step {self._last_step_ts!r}.")
            dt_step = ts_val - self._last_step_ts
            self._dt_min_seen = dt_step if self._dt_min_seen is None else min(self._dt_min_seen, dt_step)
        if self._online_is_datetime is None:
            self._online_is_datetime = is_dt
        self._last_step_ts = ts_val
        if self.max_pending is not None and len(self._pending) >= self.max_pending:
            oldest_key = next(iter(self._pending))
            del self._pending[oldest_key]
            self.dropped_pending_count_ += 1
        self._pending[ts_val] = (bin_id, self._q_trk.copy())
        hw = scales[bin_id] * np.maximum(0.0, self._q_trk)
        return float(hw) if not self._cell_shape else np.asarray(hw, dtype=np.float64)

    def update(
        self,
        origin_timestamp: float | int | np.datetime64,
        observed_score: ArrayLike | float,
        *,
        horizon: int | np.timedelta64,
        current_timestamp: float | int | np.datetime64 | None = None,
    ) -> None:
        """Apply delayed feedback for a previously stepped origin once horizon has elapsed."""
        scales, q0, _ = self._require_cal()
        assert self._q_trk is not None
        if self._last_step_ts is None:
            raise ValueError("step() must be called before update().")
        assert self._online_is_datetime is not None
        reject_guarded(observed_score, context="observed_score")
        origin_ts, orig_is_dt = _parse_scalar_ts(origin_timestamp, "origin_timestamp")
        if orig_is_dt != self._online_is_datetime:
            raise ValueError("Cannot mix datetime64 and numeric timestamps.")
        h_val = _parse_horizon(horizon, is_datetime=self._online_is_datetime)
        if current_timestamp is None:
            cur = self._last_step_ts
        else:
            cur, cur_is_dt = _parse_scalar_ts(current_timestamp, "current_timestamp")
            if cur_is_dt != self._online_is_datetime:
                raise ValueError("Cannot mix datetime64 and numeric timestamps.")
        if cur > self._last_step_ts:
            raise ValueError("current_timestamp cannot exceed last stepped timestamp.")
        if origin_ts > cur or origin_ts + h_val > cur:
            raise LeakageError("Cannot update with future or unresolved horizon feedback.")
        if origin_ts in self._pending:
            matched_ts = origin_ts
        elif self.timestamp_tol > 0.0:
            matches = [k for k in self._pending if abs(k - origin_ts) <= self.timestamp_tol]
            if len(matches) == 0:
                raise ValueError(
                    f"Origin timestamp {origin_timestamp!r} not found within timestamp_tol={self.timestamp_tol}."
                )
            if len(matches) > 1:
                raise ValueError(
                    f"Ambiguous origin timestamp {origin_timestamp!r}: {len(matches)} pending entries "
                    f"within timestamp_tol={self.timestamp_tol}."
                )
            matched_ts = matches[0]
            if matched_ts > cur or matched_ts + h_val > cur:
                raise LeakageError("Cannot update with future or unresolved horizon feedback for matched origin.")
        else:
            raise ValueError(f"Origin timestamp {origin_timestamp!r} not found in unconsumed pending steps.")
        obs = np.asarray(observed_score, dtype=np.float64)
        if isinstance(observed_score, bool) or obs.shape != self._cell_shape or not np.all(np.isfinite(obs)) or np.any(obs < 0.0):
            raise ValueError(f"observed_score must be finite, non-negative, and shape {self._cell_shape}.")
        bin_id, q_trk_origin = self._pending.pop(matched_ts)
        dt_eff = (
            self._fixed_dt_min
            if self._fixed_dt_min is not None
            else (float(self._dt_min_seen) if self._dt_min_seen is not None else 1.0)
        )
        _, gamma = self._delay_gamma(h_val, dt_eff, self.normalize_by_delay, self.eta_blk, q0)
        self._q_trk = self._q_trk + gamma * (((obs / scales[bin_id]) > q_trk_origin).astype(np.float64) - self.alpha)


class CalSelectPlus(_PhaseBase):
    """Chronological block calibration selector over granularity and pooling mode."""

    def __init__(self, alpha: float = 0.10, period: int = 24, coarse_groups: int = 5) -> None:
        reject_guarded(alpha, period, coarse_groups, context="CalSelectPlus")
        super().__init__(alpha, period, coarse_groups)
        self.selected_granularity_: str | None = None
        self.selected_pooling_: str | None = None
        self.selected_method_: str | None = None
        self.validation_scores_: dict[str, float] = {}
        self._table: FloatArray | None = None

    def fit(
        self,
        full_residuals: ArrayLike,
        full_phases: ArrayLike,
        *,
        full_wkday_phases: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
        conditioning_indices: ArrayLike | None = None,
        paired_indices: ArrayLike | None = None,
        n_folds: int = 1,
    ) -> CalSelectPlus:
        """Select (granularity, pooling) chronologically via Winkler loss with strict-< ties."""
        n_folds_i = as_non_bool_int(n_folds, "n_folds", minimum=1)
        r_full, p_full, wk_full, _, _ = self._prep(full_residuals, full_phases, full_wkday_phases, timestamps, "full")
        n = r_full.shape[0]
        folds: list[tuple[IntArray, IntArray]]
        if conditioning_indices is None and paired_indices is None:
            if n_folds_i == 1:
                if n < 4:
                    raise ValueError(f"Need >= 4 origins for chronological splitting; got {n}.")
                folds = [(np.arange(0, n // 2, dtype=np.int64), np.arange(n // 2, n, dtype=np.int64))]
            else:
                edges = np.linspace(0, n, n_folds_i + 2, dtype=np.int64)
                min_needed = max(4, 2 * (n_folds_i + 1))
                if n < min_needed or int(edges[1]) < 2 or bool(np.any(np.diff(edges) < 1)):
                    raise ValueError(f"Need >= {min_needed} origins for n_folds={n_folds_i}; got {n}.")
                folds = [
                    (
                        np.arange(0, int(edges[k + 1]), dtype=np.int64),
                        np.arange(int(edges[k + 1]), int(edges[k + 2]), dtype=np.int64),
                    )
                    for k in range(n_folds_i)
                ]
        else:
            if conditioning_indices is None or paired_indices is None:
                raise ValueError("Supply both conditioning_indices and paired_indices, or neither.")
            if n_folds_i != 1:
                raise ValueError("n_folds > 1 cannot be combined with explicit conditioning_indices/paired_indices.")
            reject_guarded(conditioning_indices, paired_indices, context="CalSelectPlus.fit")
            fa, va = np.asarray(conditioning_indices), np.asarray(paired_indices)
            if fa.ndim != 1 or va.ndim != 1 or not (np.issubdtype(fa.dtype, np.integer) and np.issubdtype(va.dtype, np.integer)):
                raise ValueError("conditioning_indices and paired_indices must be 1D integer arrays.")
            fit_idx, val_idx = fa.astype(np.int64, copy=False), va.astype(np.int64, copy=False)
            if fit_idx.size < 2 or val_idx.size < 1 or np.any((fit_idx < 0) | (fit_idx >= n)) or np.any((val_idx < 0) | (val_idx >= n)):
                raise ValueError("Invalid split index lengths or bounds.")
            if int(np.max(fit_idx)) >= int(np.min(val_idx)):
                raise LeakageError("conditioning_indices must strictly precede paired_indices.")
            folds = [(fit_idx, val_idx)]

        self.validation_scores_, best_pair, best_loss = {}, ("flat", "full"), math.inf
        for g in (_GRANULARITIES if wk_full is not None else _GRANULARITIES[:-1]):
            for mode in ("full", "recent"):
                fold_losses: list[float] = []
                for fit_idx, val_idx in folds:
                    idx = fit_idx if mode == "full" else fit_idx[fit_idx.size // 2 :]
                    r_val, p_val = r_full[val_idx], p_full[val_idx]
                    wk_val = wk_full[val_idx] if wk_full is not None else None
                    hw = self._eval_table(
                        g,
                        self._fit_table(g, r_full[idx], p_full[idx], wk_full[idx] if wk_full is not None else None),
                        p_val,
                        wk_val,
                    )
                    fold_losses.append(
                        float(np.mean(2.0 * hw + (2.0 / self.alpha) * np.maximum(r_val - hw, 0.0), dtype=np.float64))
                    )
                loss = float(np.mean(fold_losses))
                self.validation_scores_[f"{g}_{mode}"] = loss
                if loss < best_loss:
                    best_loss, best_pair = loss, (g, mode)
        best_g, best_m = best_pair
        self.selected_granularity_, self.selected_pooling_, self.selected_method_ = best_g, best_m, f"{best_g}_{best_m}"
        dep = np.arange(n, dtype=np.int64) if best_m == "full" else folds[-1][1]
        self._table = self._fit_table(best_g, r_full[dep], p_full[dep], wk_full[dep] if wk_full is not None else None)
        return self

    def half_widths(self, test_phases: ArrayLike, *, test_wkday_phases: ArrayLike | None = None) -> FloatArray:
        """Predict half-widths under the selected granularity and pooling mode."""
        return self._predict_hw(
            self.selected_granularity_,
            self._table,
            test_phases,
            test_wkday_phases,
            "test_wkday_phases is required because phase_wkday was selected.",
        )


class MatchedClockControls(_PhaseBase):
    """Zero-parameter matched calendar clock controls (Coarse, T, WeekPhase 2T)."""

    def __init__(self, alpha: float = 0.10, period: int = 24, coarse_groups: int = 5, mode: str = "T") -> None:
        reject_guarded(alpha, period, coarse_groups, mode, context="MatchedClockControls")
        super().__init__(alpha, period, coarse_groups)
        norm_mode = _CLOCK_MODES.get(str(mode).strip().lower())
        if norm_mode is None:
            raise ValueError(f"Unknown mode {mode!r}; expected one of 'coarse', 'T', 'week_phase_2T'.")
        self.mode = norm_mode
        self._gran = {"coarse": "phase_coarse", "T": "phase", "week_phase_2T": "phase_wkday"}[norm_mode]
        self._table: FloatArray | None = None

    def fit(
        self,
        residuals: ArrayLike,
        phases: ArrayLike,
        *,
        wkday_phases: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> MatchedClockControls:
        """Fit zero-parameter calendar Mondrian quantiles on calibration residuals."""
        r, p, wk, _, _ = self._prep(residuals, phases, wkday_phases, timestamps, "cal")
        self._table = self._fit_table(self._gran, r, p, wk)
        return self

    def half_widths(self, phases: ArrayLike, *, wkday_phases: ArrayLike | None = None) -> FloatArray:
        """Evaluate matched clock half-widths for query phases."""
        return self._predict_hw(self._gran, self._table, phases, wkday_phases, "wkday_phases is required for mode='week_phase_2T'.")

    @classmethod
    def fit_all(
        cls,
        residuals: ArrayLike,
        phases: ArrayLike,
        *,
        alpha: float = 0.10,
        period: int = 24,
        coarse_groups: int = 5,
        wkday_phases: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> dict[str, MatchedClockControls]:
        """Fit all applicable clock controls ('coarse', 'T', and optional 'week_phase_2T')."""
        modes = ("coarse", "T", "week_phase_2T") if wkday_phases is not None else ("coarse", "T")
        return {
            m: cls(alpha=alpha, period=period, coarse_groups=coarse_groups, mode=m).fit(
                residuals, phases, wkday_phases=wkday_phases, timestamps=timestamps
            )
            for m in modes
        }


__all__ = ["CalSelectPlus", "DelayBlockTracker", "MatchedClockControls", "weighted_conformal_quantile"]
