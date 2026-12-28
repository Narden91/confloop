"""Diagnostic evaluation metrics for closed-loop conformal prediction."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import betabinom

from confloop._contracts import make_rng, unwrap_diagnostic_array, validate_probability

FloatArray = NDArray[np.float64]


def _unwrap_finite_1d(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(unwrap_diagnostic_array(values, dtype=np.float64))
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D array.")
    return arr


def beta_binomial_coverage_check(
    covered: ArrayLike,
    n_cal: int,
    alpha: float,
    *,
    delta: float = 0.05,
) -> dict[str, float | bool]:
    """Check empirical test coverage against the exact split-conformal Beta-Binomial law."""
    if isinstance(n_cal, bool) or not isinstance(n_cal, (int, np.integer)) or n_cal < 1:
        raise ValueError(f"n_cal must be an integer >= 1; got {n_cal!r}.")
    alpha_f = validate_probability(alpha, "alpha")
    delta_f = validate_probability(delta, "delta")

    raw = unwrap_diagnostic_array(covered)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("covered must be a non-empty 1D array.")
    if raw.dtype == np.bool_:
        ind = raw.astype(np.int64)
    else:
        arr_f = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isin(arr_f, (0.0, 1.0))):
            raise ValueError("covered must contain only boolean or {0, 1} values.")
        ind = arr_f.astype(np.int64)

    n_test = int(ind.size)
    hits = int(np.sum(ind))
    empirical = hits / n_test
    n_cal_i = int(n_cal)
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
    if y.size == 0 or y.shape != lo.shape or y.shape != hi.shape:
        raise ValueError("y_true, lower, and upper must be non-empty arrays with matching shapes.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y_true must contain only finite values.")
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or not np.all(lo <= hi):
        raise ValueError("lower and upper must be non-NaN with lower <= upper everywhere.")

    penalty = np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi)
    return np.asarray((hi - lo) + (2.0 / alpha_f) * penalty, dtype=np.float64)


def fdp_fcr(
    selected: ArrayLike,
    true_good: ArrayLike,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
    y_true: ArrayLike | None = None,
) -> dict[str, float]:
    """Compute False Discovery Proportion (FDP) and optional False Coverage-statement Rate (FCR)."""
    raw_good = unwrap_diagnostic_array(true_good)
    if raw_good.ndim != 1 or raw_good.size == 0:
        raise ValueError("true_good must be a non-empty 1D array.")
    if raw_good.dtype == np.bool_:
        good = raw_good
    else:
        good_f = np.asarray(raw_good, dtype=np.float64)
        if not np.all(np.isin(good_f, (0.0, 1.0))):
            raise ValueError("true_good must contain only boolean or {0, 1} values.")
        good = good_f.astype(np.bool_)

    n_pool = good.size
    raw_sel = unwrap_diagnostic_array(selected)
    if raw_sel.ndim != 1:
        raise ValueError("selected must be a 1D boolean mask or 1D index array.")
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
    else:
        raise TypeError("selected must be a boolean mask or integer index array.")

    n_sel = int(idx.size)
    fdp = 0.0 if n_sel == 0 else float(np.mean(~good[idx]))

    if lower is None or upper is None or y_true is None:
        fcr = math.nan
    else:
        lo = np.asarray(unwrap_diagnostic_array(lower, dtype=np.float64))
        hi = np.asarray(unwrap_diagnostic_array(upper, dtype=np.float64))
        y = np.asarray(unwrap_diagnostic_array(y_true, dtype=np.float64))
        if lo.shape != (n_pool,) or hi.shape != (n_pool,) or y.shape != (n_pool,):
            raise ValueError(f"lower, upper, and y_true must all have shape ({n_pool},).")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or not np.all(lo <= hi):
            raise ValueError("lower and upper must be non-NaN with lower <= upper.")
        if not np.all(np.isfinite(y)):
            raise ValueError("y_true must contain only finite values.")
        fcr = 0.0 if n_sel == 0 else float(np.mean((y[idx] < lo[idx]) | (y[idx] > hi[idx])))

    return {"fdp": fdp, "fcr": fcr, "n_selected": float(n_sel)}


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
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_key[j] == sorted_key[i]:
            j += 1
        if j - i > 1:
            sorted_r[i:j] = float(np.mean(sorted_r[i:j]))
        i = j

    cum_risk = np.cumsum(sorted_r) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(cum_risk))


def moving_block_bootstrap_ci(
    x: ArrayLike,
    block_len: int = 24,
    n_boot: int = 2000,
    rng: np.random.Generator | int | None = None,
    *,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute Kuensch moving-block bootstrap confidence interval (mean, lo, hi)."""
    arr = _unwrap_finite_1d(x, "x")
    n = arr.size
    if isinstance(block_len, bool) or not isinstance(block_len, (int, np.integer)) or not 1 <= block_len <= n:
        raise ValueError(f"block_len must satisfy 1 <= block_len <= {n}; got {block_len!r}.")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError(f"n_boot must be >= 1; got {n_boot!r}.")
    alpha_f = validate_probability(alpha, "alpha")

    gen = make_rng(rng)
    mean = float(np.mean(arr))
    if n == 1:
        return mean, mean, mean

    b_len = int(block_len)
    n_starts = n - b_len + 1
    n_blocks = math.ceil(n / b_len)
    offsets = np.arange(b_len, dtype=np.intp)
    boot_means = np.empty(int(n_boot), dtype=np.float64)

    chunk = max(1, min(int(n_boot), 2_000_000 // (n_blocks * b_len)))
    done = 0
    while done < n_boot:
        take = min(chunk, int(n_boot) - done)
        starts = gen.integers(0, n_starts, size=(take, n_blocks))
        idx = (starts[..., None] + offsets).reshape(take, n_blocks * b_len)[:, :n]
        boot_means[done : done + take] = arr[idx].mean(axis=1)
        done += take

    lo = float(np.quantile(boot_means, alpha_f / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha_f / 2.0))
    return mean, lo, hi


def holm_bonferroni(pvalues: ArrayLike) -> FloatArray:
    """Compute step-down Holm-Bonferroni adjusted p-values in original order."""
    raw = np.asarray(unwrap_diagnostic_array(pvalues, dtype=np.float64))
    if raw.ndim != 1:
        raise ValueError("pvalues must be a 1D array.")
    if raw.size == 0:
        return np.empty((0,), dtype=np.float64)
    if not np.all(np.isfinite(raw)) or np.any((raw < 0.0) | (raw > 1.0)):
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
    "winkler_score",
]
