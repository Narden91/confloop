"""Diagnostic evaluation metrics for closed-loop conformal prediction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import betabinom

from confloop._contracts import (
    as_finite_1d,
    as_non_bool_int,
    make_rng,
    reject_guarded,
    unwrap_diagnostic_array,
    validate_probability,
)

FloatArray = NDArray[np.float64]


def _unwrap_finite_1d(values: ArrayLike, name: str, *, allow_empty: bool = False) -> FloatArray:
    return as_finite_1d(unwrap_diagnostic_array(values), name, allow_empty=allow_empty)


def _as_binary_1d(values: ArrayLike, name: str) -> NDArray[np.int64]:
    raw = unwrap_diagnostic_array(values)
    reject_guarded(raw, context=name)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if raw.dtype == np.bool_:
        return raw.astype(np.int64)
    arr_f = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)) or not np.all(np.isin(arr_f, (0.0, 1.0))):
        raise ValueError(f"{name} must contain only boolean or {{0, 1}} values.")
    return arr_f.astype(np.int64)


def beta_binomial_coverage_check(
    covered: ArrayLike,
    n_cal: int,
    alpha: float,
    *,
    delta: float = 0.05,
) -> dict[str, float | bool]:
    """Check empirical test coverage against the exact split-conformal Beta-Binomial law."""
    n_cal_i = as_non_bool_int(n_cal, "n_cal", minimum=1)
    alpha_f = validate_probability(alpha, "alpha")
    delta_f = validate_probability(delta, "delta")
    ind = _as_binary_1d(covered, "covered")

    n_test = int(ind.size)
    hits = int(np.sum(ind))
    empirical = hits / n_test
    k = math.ceil((n_cal_i + 1) * (1.0 - alpha_f))

    if k > n_cal_i:
        perfect = hits == n_test
        return {
            "empirical_coverage": float(empirical),
            "expected_coverage": 1.0,
            "theoretical_std": 0.0,
            "beta_lower": 1.0,
            "beta_upper": 1.0,
            "within_band": perfect,
            "p_value": 1.0 if perfect else 0.0,
        }

    b = n_cal_i + 1 - k
    expected = k / (n_cal_i + 1)
    theo_std = float(betabinom.std(n_test, k, b) / n_test)
    lo = float(betabinom.ppf(delta_f / 2.0, n_test, k, b) / n_test)
    hi = float(betabinom.ppf(1.0 - delta_f / 2.0, n_test, k, b) / n_test)
    p_left = float(betabinom.cdf(hits, n_test, k, b))
    p_right = float(betabinom.sf(hits - 1, n_test, k, b))
    p_val = min(1.0, 2.0 * min(p_left, p_right))

    return {
        "empirical_coverage": float(empirical),
        "expected_coverage": float(expected),
        "theoretical_std": theo_std,
        "beta_lower": lo,
        "beta_upper": hi,
        "within_band": bool(lo <= empirical <= hi),
        "p_value": float(p_val),
    }


def winkler_score(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    alpha: float,
) -> FloatArray:
    """Compute per-sample Winkler interval score (width plus 2/alpha miss penalty)."""
    alpha_f = validate_probability(alpha, "alpha")
    y = np.asarray(unwrap_diagnostic_array(y_true, dtype=np.float64))
    lo = np.asarray(unwrap_diagnostic_array(lower, dtype=np.float64))
    hi = np.asarray(unwrap_diagnostic_array(upper, dtype=np.float64))
    reject_guarded(y, lo, hi, context="winkler_score")
    if y.size == 0 or y.shape != lo.shape or y.shape != hi.shape:
        raise ValueError("y_true, lower, and upper must be non-empty arrays with matching shapes.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y_true must contain only finite values.")
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or not np.all(lo <= hi):
        raise ValueError("lower and upper must be non-NaN with lower <= upper everywhere.")

    penalty = np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi)
    return np.asarray((hi - lo) + (2.0 / alpha_f) * penalty, dtype=np.float64)


def pinball_loss(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    tau: float,
) -> FloatArray:
    """Compute per-sample quantile pinball (check) loss at level ``tau`` in (0, 1)."""
    tau_f = validate_probability(tau, "tau")
    y = np.asarray(unwrap_diagnostic_array(y_true, dtype=np.float64))
    yhat = np.asarray(unwrap_diagnostic_array(y_pred, dtype=np.float64))
    reject_guarded(y, yhat, context="pinball_loss")
    if y.size == 0 or y.shape != yhat.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays with matching shapes.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(yhat)):
        raise ValueError("y_true and y_pred must contain only finite values.")

    diff = y - yhat
    return np.asarray(np.maximum(tau_f * diff, (tau_f - 1.0) * diff), dtype=np.float64)


def fdp_fcr(
    selected: ArrayLike,
    true_good: ArrayLike,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
    y_true: ArrayLike | None = None,
) -> dict[str, float]:
    """Compute False Discovery Proportion (FDP) and optional False Coverage-statement Rate (FCR)."""
    good = _as_binary_1d(true_good, "true_good").astype(np.bool_)
    n_pool = good.size
    raw_sel = unwrap_diagnostic_array(selected)
    reject_guarded(raw_sel, context="selected")
    if raw_sel.ndim != 1:
        raise ValueError("selected must be a 1D boolean mask or 1D index array.")
    idx: NDArray[np.intp]
    if raw_sel.size == 0:
        idx = np.empty((0,), dtype=np.intp)
    elif raw_sel.dtype == np.bool_:
        if raw_sel.size != n_pool:
            raise ValueError(f"Boolean selected mask length {raw_sel.size} != pool size {n_pool}.")
        idx = np.flatnonzero(raw_sel)
    elif np.issubdtype(raw_sel.dtype, np.integer):
        idx = np.asarray(raw_sel, dtype=np.intp)
        if np.any((idx < 0) | (idx >= n_pool)):
            raise ValueError(f"selected indices must lie in [0, {n_pool}).")
        if np.unique(idx).size != idx.size:
            raise ValueError("selected integer indices must be unique.")
    else:
        raise TypeError("selected must be a boolean mask or integer index array.")

    n_sel = int(idx.size)
    fdp = 0.0 if n_sel == 0 else float(np.mean(~good[idx]))

    if lower is None and upper is None and y_true is None:
        fcr = math.nan
    elif lower is None or upper is None or y_true is None:
        raise ValueError("lower, upper, and y_true must all be provided or all omitted.")
    else:
        lo = np.asarray(unwrap_diagnostic_array(lower, dtype=np.float64))
        hi = np.asarray(unwrap_diagnostic_array(upper, dtype=np.float64))
        y = np.asarray(unwrap_diagnostic_array(y_true, dtype=np.float64))
        reject_guarded(lo, hi, y, context="fdp_fcr")
        if lo.shape != (n_pool,) or hi.shape != (n_pool,) or y.shape != (n_pool,):
            raise ValueError(f"lower, upper, and y_true must all have shape ({n_pool},).")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or not np.all(lo <= hi):
            raise ValueError("lower and upper must be non-NaN with lower <= upper.")
        if not np.all(np.isfinite(y)):
            raise ValueError("y_true must contain only finite values.")
        fcr = 0.0 if n_sel == 0 else float(np.mean((y[idx] < lo[idx]) | (y[idx] > hi[idx])))

    return {"fdp": fdp, "fcr": fcr, "n_selected": float(n_sel)}


def worst_group_coverage(
    covered: ArrayLike,
    groups: ArrayLike,
    *,
    min_group_size: int = 1,
) -> dict[str, Any]:
    """Compute worst-group empirical coverage across subgroups with at least ``min_group_size`` items."""
    min_size = as_non_bool_int(min_group_size, "min_group_size", minimum=1)
    ind = _as_binary_1d(covered, "covered")
    raw_grp = unwrap_diagnostic_array(groups)
    reject_guarded(raw_grp, context="groups")
    if raw_grp.ndim != 1 or raw_grp.size != ind.size:
        raise ValueError(f"groups must be a 1D array of length {ind.size}; got shape {raw_grp.shape}.")
    if np.issubdtype(raw_grp.dtype, np.floating) and not np.all(np.isfinite(raw_grp)):
        raise ValueError("groups must contain only finite values.")

    group_coverages: dict[Any, float] = {}
    group_counts: dict[Any, int] = {}
    n_dropped = 0

    if raw_grp.dtype == object:
        acc: dict[Any, list[int]] = {}
        for g_val, c_val in zip(raw_grp.tolist(), ind.tolist(), strict=True):
            if isinstance(g_val, (float, np.floating)) and not math.isfinite(float(g_val)):
                raise ValueError("groups must contain only finite values.")
            entry = acc.get(g_val)
            if entry is None:
                acc[g_val] = [int(c_val), 1]
            else:
                entry[0] += int(c_val)
                entry[1] += 1
        for key, (hits, cnt) in acc.items():
            if cnt >= min_size:
                group_coverages[key] = hits / cnt
                group_counts[key] = cnt
            else:
                n_dropped += 1
    else:
        uniq, inverse, counts = np.unique(raw_grp, return_inverse=True, return_counts=True)
        hits_arr = np.bincount(inverse, weights=ind.astype(np.float64), minlength=uniq.size)
        for idx_g, g_raw in enumerate(uniq):
            cnt = int(counts[idx_g])
            if cnt >= min_size:
                key = g_raw.item() if isinstance(g_raw, np.generic) else g_raw
                group_coverages[key] = float(hits_arr[idx_g] / cnt)
                group_counts[key] = cnt
            else:
                n_dropped += 1

    if not group_coverages:
        raise ValueError(f"No group has at least min_group_size={min_size} samples.")

    worst_grp = min(group_coverages, key=lambda g: group_coverages[g])
    return {
        "worst_coverage": float(group_coverages[worst_grp]),
        "worst_group": worst_grp,
        "worst_group_size": int(group_counts[worst_grp]),
        "overall_coverage": float(np.mean(ind)),
        "group_coverages": group_coverages,
        "group_counts": group_counts,
        "n_groups": len(group_coverages),
        "n_dropped_groups": n_dropped,
    }


def aurc(
    risks: ArrayLike,
    scores: ArrayLike,
    *,
    higher_is_uncertain: bool = True,
) -> float:
    """Compute tie-averaged Area Under the Risk-Coverage curve."""
    r = _unwrap_finite_1d(risks, "risks")
    s = _unwrap_finite_1d(scores, "scores")
    if r.size != s.size:
        raise ValueError(f"Mismatched lengths for aurc: {r.size} vs {s.size}.")

    key = s if higher_is_uncertain else -s
    order = np.argsort(key, kind="mergesort")
    sorted_key = key[order]
    sorted_r = r[order].astype(np.float64, copy=True)

    n = sorted_r.size
    if n > 1:
        changes = np.flatnonzero(sorted_key[1:] != sorted_key[:-1]) + 1
        if changes.size < n - 1:
            starts = np.concatenate((np.array([0], dtype=np.intp), changes))
            ends = np.concatenate((changes, np.array([n], dtype=np.intp)))
            lengths = ends - starts
            if np.any(lengths > 1):
                group_means = np.add.reduceat(sorted_r, starts) / lengths
                sorted_r = np.repeat(group_means, lengths)

    cum_risk = np.cumsum(sorted_r) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(cum_risk))


def moving_block_bootstrap_ci(
    x: ArrayLike,
    block_len: int = 24,
    n_boot: int = 2000,
    rng: np.random.Generator | int | None = None,
    *,
    alpha: float = 0.05,
    circular: bool = False,
) -> tuple[float, float, float]:
    """Compute moving-block (or Politis-Romano circular) bootstrap confidence interval."""
    arr = _unwrap_finite_1d(x, "x")
    n = arr.size
    b_len = as_non_bool_int(block_len, "block_len", minimum=1)
    if b_len > n:
        raise ValueError(f"block_len must satisfy 1 <= block_len <= {n}; got {block_len!r}.")
    n_boot_i = as_non_bool_int(n_boot, "n_boot", minimum=1)
    alpha_f = validate_probability(alpha, "alpha")
    reject_guarded(circular, context="circular")
    if not isinstance(circular, (bool, np.bool_)):
        raise ValueError(f"circular must be a boolean; got {circular!r}.")
    is_circular = bool(circular)

    gen = make_rng(rng)
    mean = float(np.mean(arr))
    if n == 1:
        return mean, mean, mean

    n_starts = n if is_circular else n - b_len + 1
    n_blocks = math.ceil(n / b_len)
    rem = n - (n_blocks - 1) * b_len

    ext = np.concatenate((arr, arr[: b_len - 1])) if (is_circular and b_len > 1) else arr
    cs = np.empty(ext.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(ext, out=cs[1:])
    full_block_sums = cs[b_len : b_len + n_starts] - cs[:n_starts]
    tail_block_sums = cs[rem : rem + n_starts] - cs[:n_starts] if rem < b_len else full_block_sums

    boot_means = np.empty(n_boot_i, dtype=np.float64)
    inv_n = 1.0 / float(n)
    chunk = max(1, min(n_boot_i, 250_000 // max(1, n_blocks)))
    done = 0
    while done < n_boot_i:
        take = min(chunk, n_boot_i - done)
        starts = gen.integers(0, n_starts, size=(take, n_blocks))
        if rem == b_len:
            boot_sums = full_block_sums[starts].sum(axis=1)
        else:
            boot_sums = full_block_sums[starts[:, :-1]].sum(axis=1) + tail_block_sums[starts[:, -1]]
        boot_means[done : done + take] = boot_sums * inv_n
        done += take

    lo = float(np.quantile(boot_means, alpha_f / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha_f / 2.0))
    return mean, lo, hi


def holm_bonferroni(pvalues: ArrayLike) -> FloatArray:
    """Compute step-down Holm-Bonferroni adjusted p-values in original order."""
    raw = _unwrap_finite_1d(pvalues, "pvalues", allow_empty=True)
    if raw.size == 0:
        return np.empty((0,), dtype=np.float64)
    if np.any((raw < 0.0) | (raw > 1.0)):
        raise ValueError("pvalues must lie in [0, 1] and be finite.")

    m = raw.size
    order = np.argsort(raw, kind="mergesort")
    factors = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(raw[order] * factors))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


__all__ = [
    "aurc",
    "beta_binomial_coverage_check",
    "fdp_fcr",
    "holm_bonferroni",
    "moving_block_bootstrap_ci",
    "pinball_loss",
    "winkler_score",
    "worst_group_coverage",
]
