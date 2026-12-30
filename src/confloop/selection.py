"""Exchangeable and weighted batch conformal selection (C-thin vs C-rank)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import (
    as_finite_1d,
    as_finite_float,
    as_non_bool_int,
    check_disjoint_units,
    make_rng,
    reject_guarded,
    validate_probability,
)

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]


def _resolve_tie_keys(
    m: int,
    n: int,
    rng: np.random.Generator | int | None,
    tie_keys_cal: ArrayLike | None,
    tie_keys_test: ArrayLike | None,
) -> tuple[FloatArray, FloatArray]:
    if (tie_keys_cal is None) != (tie_keys_test is None):
        raise ValueError("tie_keys_cal and tie_keys_test must both be provided or both omitted.")
    if tie_keys_cal is None:
        gen = make_rng(rng)
        eta = gen.random(m + n)
        while np.unique(eta).size != m + n:
            eta = gen.random(m + n)
        return eta[:m], eta[m:]
    assert tie_keys_test is not None
    eta_cal = as_finite_1d(tie_keys_cal, "tie_keys_cal")
    eta_test = as_finite_1d(tie_keys_test, "tie_keys_test", allow_empty=True)
    if eta_cal.size != m or eta_test.size != n:
        raise ValueError("tie_keys_cal and tie_keys_test must align with scores_cal and scores_test.")
    if np.unique(np.concatenate([eta_cal, eta_test])).size != m + n:
        raise ValueError("All tie keys across calibration and test slots must be unique.")
    return eta_cal, eta_test


def lexicographic_pvalues(
    scores_cal: ArrayLike,
    scores_test: ArrayLike,
    rng: np.random.Generator | int | None = None,
    *,
    tie_keys_cal: ArrayLike | None = None,
    tie_keys_test: ArrayLike | None = None,
) -> FloatArray:
    """Compute exact split-conformal p-values with vectorized lexicographic tie-breaking."""
    reject_guarded(scores_cal, scores_test, rng, tie_keys_cal, tie_keys_test, context="lexicographic_pvalues")
    cal = as_finite_1d(scores_cal, "scores_cal")
    test = as_finite_1d(scores_test, "scores_test", allow_empty=True)
    m, n = cal.size, test.size
    eta_cal, eta_test = _resolve_tie_keys(m, n, rng, tie_keys_cal, tie_keys_test)
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    all_scores = np.concatenate((cal, test))
    all_keys = np.concatenate((eta_cal, eta_test))
    is_cal = np.zeros(m + n, dtype=np.intp)
    is_cal[:m] = 1
    order = np.lexsort((all_keys, all_scores))
    ranks = np.empty(m + n, dtype=np.intp)
    ranks[order] = np.cumsum(is_cal[order])
    counts = 1 + ranks[m:]
    return np.asarray(counts, dtype=np.float64) / float(m + 1)


def weighted_lexicographic_pvalues(
    scores_cal: ArrayLike,
    scores_test: ArrayLike,
    weights_cal: ArrayLike,
    weights_test: ArrayLike,
    rng: np.random.Generator | int | None = None,
    *,
    tie_keys_cal: ArrayLike | None = None,
    tie_keys_test: ArrayLike | None = None,
) -> FloatArray:
    """Compute weighted split-conformal p-values with vectorized lexicographic tie-breaking."""
    reject_guarded(
        scores_cal,
        scores_test,
        weights_cal,
        weights_test,
        rng,
        tie_keys_cal,
        tie_keys_test,
        context="weighted_lexicographic_pvalues",
    )
    cal = as_finite_1d(scores_cal, "scores_cal")
    test = as_finite_1d(scores_test, "scores_test", allow_empty=True)
    w_cal = as_finite_1d(weights_cal, "weights_cal", non_negative=True)
    w_test = as_finite_1d(weights_test, "weights_test", allow_empty=True, non_negative=True)
    m, n = cal.size, test.size
    if w_cal.size != m:
        raise ValueError(f"weights_cal length ({w_cal.size}) must match scores_cal length ({m}).")
    if w_test.size != n:
        raise ValueError(f"weights_test length ({w_test.size}) must match scores_test length ({n}).")
    total_cal_w = float(np.sum(w_cal))
    if total_cal_w <= 0.0:
        raise ValueError("weights_cal must have strictly positive sum.")
    eta_cal, eta_test = _resolve_tie_keys(m, n, rng, tie_keys_cal, tie_keys_test)
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    all_scores = np.concatenate((cal, test))
    all_keys = np.concatenate((eta_cal, eta_test))
    cal_w_padded = np.concatenate((w_cal, np.zeros(n, dtype=np.float64)))
    order = np.lexsort((all_keys, all_scores))
    ranks_w = np.empty(m + n, dtype=np.float64)
    ranks_w[order] = np.cumsum(cal_w_padded[order])
    preceding_w = ranks_w[m:]
    pvals = (w_test + preceding_w) / (w_test + total_cal_w)
    return np.asarray(np.clip(pvals, 0.0, 1.0), dtype=np.float64)


def bh_select(pvalues: ArrayLike, q: float) -> IndexArray:
    """Run step-up Benjamini-Hochberg selection and return sorted 0-based indices."""
    reject_guarded(pvalues, q, context="bh_select")
    q_f = validate_probability(q, "q", open_low=True, open_high=False)
    p = as_finite_1d(pvalues, "pvalues", allow_empty=True)
    if p.size > 0 and np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("pvalues must lie in [0, 1].")
    m = p.size
    if m == 0:
        return np.empty((0,), dtype=np.intp)
    p_sorted = np.sort(p, kind="mergesort")
    hits = np.flatnonzero(p_sorted <= ((np.arange(1, m + 1, dtype=np.float64) * q_f) / float(m)) * (1.0 + 1e-14))
    if hits.size == 0:
        return np.empty((0,), dtype=np.intp)
    return np.flatnonzero(p <= float(p_sorted[int(hits[-1])])).astype(np.intp, copy=False)


def uniform_thin(discovery_idx: ArrayLike, capacity: int, rng: np.random.Generator | int | None = None) -> IndexArray:
    """Retain up to ``capacity`` discoveries uniformly without replacement (C-thin)."""
    reject_guarded(discovery_idx, capacity, rng, context="uniform_thin")
    cap = as_non_bool_int(capacity, "capacity", minimum=0)
    raw = np.asarray(discovery_idx)
    if raw.ndim != 1:
        raise ValueError(f"discovery_idx must be 1D; got shape {raw.shape}.")
    if raw.size == 0 or cap == 0:
        return np.empty((0,), dtype=np.intp)
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError("discovery_idx must contain integer indices.")
    idx = np.sort(np.asarray(raw, dtype=np.intp))
    if idx.size <= cap:
        return idx
    return np.sort(np.asarray(make_rng(rng).choice(idx, size=cap, replace=False), dtype=np.intp))


def bh_fcr_intervals(
    cal_residuals: ArrayLike,
    pred_means: ArrayLike,
    pred_scales: ArrayLike,
    selected_index: ArrayLike,
    n_test: int,
    q: float,
    *,
    dependence: Literal["by_harmonic", "independent_simple"] = "by_harmonic",
) -> tuple[FloatArray, FloatArray]:
    """Construct Benjamini-Yekutieli FCR-adjusted split-conformal intervals for selected units.

    Parameters
    ----------
    dependence : {"by_harmonic", "independent_simple"}, default="by_harmonic"
        ``"by_harmonic"`` divides ``q`` by the harmonic number ``H_{n_test}``
        (Benjamini & Yekutieli, 2005, Theorem 2) for valid FCR control under arbitrary
        dependence and general selection rules. ``"independent_simple"`` uses the sharper
        unadjusted level ``q * |S| / n_test`` (BY Theorem 1), which requires independent test
        units and a monotone (R_min-stable) selection rule.

    Notes
    -----
    Exact finite-sample FCR <= q requires ``cal_residuals`` to be independent of the selection
    event ``selected_index`` (e.g., from a fresh calibration split). For selective conformal
    inference with shared calibration data, see Bao et al. (2024, Biometrika 111(3):727-742,
    arXiv:2301.00584).
    """
    reject_guarded(
        cal_residuals,
        pred_means,
        pred_scales,
        selected_index,
        n_test,
        q,
        dependence,
        context="bh_fcr_intervals",
    )
    if dependence not in ("by_harmonic", "independent_simple"):
        raise ValueError(f"dependence must be 'by_harmonic' or 'independent_simple'; got {dependence!r}.")
    res = as_finite_1d(cal_residuals, "cal_residuals", non_negative=True)
    means = as_finite_1d(pred_means, "pred_means")
    scales = as_finite_1d(pred_scales, "pred_scales")
    if means.size != scales.size:
        raise ValueError(f"pred_means ({means.size}) and pred_scales ({scales.size}) must have equal length.")
    if np.any(scales <= 0.0):
        raise ValueError("pred_scales must be strictly positive.")

    raw_sel = np.asarray(selected_index)
    if raw_sel.ndim != 1:
        raise ValueError(f"selected_index must be 1D; got shape {raw_sel.shape}.")
    if raw_sel.dtype == np.bool_:
        raise ValueError("selected_index must contain non-bool integer indices, not booleans.")
    sel: IndexArray
    if raw_sel.size == 0:
        sel = np.empty((0,), dtype=np.intp)
    else:
        if not np.issubdtype(raw_sel.dtype, np.integer):
            raise TypeError("selected_index must contain integer indices.")
        sel = np.asarray(raw_sel, dtype=np.intp)
        if np.any((sel < 0) | (sel >= means.size)):
            raise ValueError(f"selected_index entries must lie in [0, {means.size}).")
        if np.unique(sel).size != sel.size:
            raise ValueError("selected_index must contain unique indices.")

    n_test_i = as_non_bool_int(n_test, "n_test", minimum=max(1, int(sel.size)))
    q_f = validate_probability(q, "q", open_low=True, open_high=False)

    if sel.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    if dependence == "by_harmonic":
        harmonic = math.fsum(1.0 / k_idx for k_idx in range(1, n_test_i + 1))
        alpha_fcr = min(1.0, q_f * float(sel.size) / (float(n_test_i) * harmonic))
    else:
        alpha_fcr = min(1.0, q_f * float(sel.size) / float(n_test_i))
    m = res.size
    k = math.ceil((m + 1) * (1.0 - alpha_fcr))
    half: FloatArray
    if k > m:
        half = np.full(sel.size, math.inf, dtype=np.float64)
        return np.asarray(means[sel] - half, dtype=np.float64), np.asarray(means[sel] + half, dtype=np.float64)
    q_fcr = 0.0 if k <= 0 else float(np.partition(res, k - 1)[k - 1])
    half = q_fcr * scales[sel]
    return np.asarray(means[sel] - half, dtype=np.float64), np.asarray(means[sel] + half, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class BatchSplit:
    """Frozen random calibration/test role split and independent tie keys for one pool."""

    cal_index: IndexArray
    test_index: IndexArray
    tie_keys: FloatArray
    pool_size: int
    unit_ids: tuple[Hashable, ...] | None = None


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Batch conformal selection output with pool-level indices for C-full, C-thin, and C-rank."""

    pvalues: FloatArray
    discovery_index: IndexArray
    selected_index: IndexArray
    rank_selected_index: IndexArray
    cal_index: IndexArray
    test_index: IndexArray
    capacity: int
    strategy: Literal["thin", "rank", "full"]


class BatchConformalSelector:
    """Closed-loop batch conformal selector implementing C-thin and C-rank control."""

    def __init__(self, q: float = 0.2, cal_fraction: float = 0.5, rng: np.random.Generator | int | None = None) -> None:
        self.q = validate_probability(q, "q", open_low=True, open_high=False)
        self.cal_fraction = validate_probability(cal_fraction, "cal_fraction")
        self.rng = make_rng(rng)
        self._seen_units: set[Hashable] = set()

    @property
    def seen_units(self) -> frozenset[Hashable]:
        """Read-only snapshot of unit IDs seen across non-duplicate splits."""
        return frozenset(self._seen_units)

    def reset_seen_units(self) -> None:
        """Reset tracked unit IDs for controlled multi-experiment reuse."""
        self._seen_units.clear()

    def split_batch(
        self, n_pool: int, *, cal_size: int | None = None, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False
    ) -> BatchSplit:
        """Draw a uniform calibration subset and independent tie keys before seeing labels."""
        reject_guarded(n_pool, cal_size, unit_ids, allow_duplicate_units, context="split_batch")
        n = as_non_bool_int(n_pool, "n_pool", minimum=2)
        m = min(max(1, round(self.cal_fraction * n)), n - 1) if cal_size is None else as_non_bool_int(cal_size, "cal_size", minimum=1)
        if m >= n:
            raise ValueError(f"cal_size must be < n_pool ({n}); got {m}.")
        checked_ids: tuple[Hashable, ...] | None = None
        if unit_ids is not None:
            seen = None if allow_duplicate_units else self._seen_units
            checked_ids, unique_ids = check_disjoint_units(unit_ids, seen_units=seen, allow_duplicates=allow_duplicate_units, context="split_batch")
            if len(checked_ids) != n:
                raise ValueError(f"unit_ids length ({len(checked_ids)}) must equal n_pool ({n}).")
            if not allow_duplicate_units:
                self._seen_units.update(unique_ids)

        cal_idx = np.sort(self.rng.choice(n, size=m, replace=False)).astype(np.intp, copy=False)
        mask = np.ones(n, dtype=np.bool_)
        mask[cal_idx] = False
        test_idx = np.flatnonzero(mask).astype(np.intp, copy=False)
        tie_keys = self.rng.random(n)
        while np.unique(tie_keys).size != n:
            tie_keys = self.rng.random(n)
        for arr in (cal_idx, test_idx, tie_keys):
            arr.setflags(write=False)
        return BatchSplit(cal_index=cal_idx, test_index=test_idx, tie_keys=tie_keys, pool_size=n, unit_ids=checked_ids)

    def select_after_cal(
        self, split: BatchSplit, *, cal_labels: ArrayLike, pred_means: ArrayLike, pred_scales: ArrayLike,
        threshold: float, capacity: int | None = None, strategy: Literal["thin", "rank", "full"] = "thin", minimize: bool = True,
    ) -> SelectionResult:
        """Compute directional BH discoveries and apply C-thin / C-rank capacity selection."""
        reject_guarded(split, cal_labels, pred_means, pred_scales, threshold, capacity, strategy, minimize, context="select_after_cal")
        if strategy not in ("thin", "rank", "full"):
            raise ValueError(f"strategy must be 'thin', 'rank', or 'full'; got {strategy!r}.")
        thresh = as_finite_float(threshold, "threshold")

        labels = as_finite_1d(cal_labels, "cal_labels")
        means = as_finite_1d(pred_means, "pred_means")
        scales = as_finite_1d(pred_scales, "pred_scales")
        if means.size != split.pool_size or scales.size != split.pool_size:
            raise ValueError(f"pred_means and pred_scales must have length {split.pool_size}.")
        if labels.size != split.cal_index.size:
            raise ValueError(f"cal_labels length ({labels.size}) != cal_index ({split.cal_index.size}).")
        if np.any(scales <= 0.0):
            raise ValueError("pred_scales must be strictly positive.")

        cap = int(split.test_index.size) if capacity is None else as_non_bool_int(capacity, "capacity", minimum=0)
        cal_i, test_i = split.cal_index, split.test_index
        sign = -1.0 if minimize else 1.0
        pvalues = lexicographic_pvalues(
            sign * (labels - means[cal_i]) / scales[cal_i], sign * (thresh - means[test_i]) / scales[test_i],
            tie_keys_cal=split.tie_keys[cal_i], tie_keys_test=split.tie_keys[test_i],
        )
        discovery_index = np.sort(test_i[bh_select(pvalues, self.q)]).astype(np.intp, copy=False)
        thin_selected = uniform_thin(discovery_index, cap, self.rng)
        rank_cap = min(cap, int(discovery_index.size))
        rank_selected: IndexArray
        if rank_cap == 0:
            rank_selected = np.empty((0,), dtype=np.intp)
        else:
            ranked = sorted(discovery_index.tolist(), key=lambda idx: (float(means[idx]) if minimize else -float(means[idx]), float(split.tie_keys[idx])))
            rank_selected = np.sort(np.asarray(ranked[:rank_cap], dtype=np.intp))

        selected = thin_selected if strategy == "thin" else (rank_selected if strategy == "rank" else discovery_index)
        return SelectionResult(
            pvalues=pvalues, discovery_index=discovery_index, selected_index=selected,
            rank_selected_index=rank_selected, cal_index=cal_i, test_index=test_i, capacity=cap, strategy=strategy,
        )


__all__ = [
    "BatchConformalSelector",
    "BatchSplit",
    "SelectionResult",
    "bh_fcr_intervals",
    "bh_select",
    "lexicographic_pvalues",
    "uniform_thin",
    "weighted_lexicographic_pvalues",
]
