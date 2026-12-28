"""Exchangeable batch conformal selection (C-thin vs C-rank)."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import check_disjoint_units, make_rng, reject_guarded, validate_probability

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]


def _as_finite_1d(values: ArrayLike, name: str, *, allow_empty: bool = False) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or (not allow_empty and arr.size == 0) or (arr.size > 0 and not np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a {'1D' if allow_empty else 'non-empty 1D'} finite array.")
    return arr


def _non_bool_int(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def lexicographic_pvalues(
    scores_cal: ArrayLike, scores_test: ArrayLike, rng: np.random.Generator | int | None = None,
    *, tie_keys_cal: ArrayLike | None = None, tie_keys_test: ArrayLike | None = None,
) -> FloatArray:
    """Compute exact split-conformal p-values with lexicographic tie-breaking."""
    reject_guarded(scores_cal, scores_test, rng, tie_keys_cal, tie_keys_test, context="lexicographic_pvalues")
    cal, test = _as_finite_1d(scores_cal, "scores_cal"), _as_finite_1d(scores_test, "scores_test", allow_empty=True)
    m, n = cal.size, test.size
    if (tie_keys_cal is None) != (tie_keys_test is None):
        raise ValueError("tie_keys_cal and tie_keys_test must both be provided or both omitted.")
    if tie_keys_cal is None:
        gen = make_rng(rng)
        eta = gen.random(m + n)
        while np.unique(eta).size != m + n:
            eta = gen.random(m + n)
        eta_cal, eta_test = eta[:m], eta[m:]
    else:
        assert tie_keys_test is not None
        eta_cal, eta_test = _as_finite_1d(tie_keys_cal, "tie_keys_cal"), _as_finite_1d(tie_keys_test, "tie_keys_test", allow_empty=True)
        if eta_cal.size != m or eta_test.size != n:
            raise ValueError("tie_keys_cal and tie_keys_test must align with scores_cal and scores_test.")
        if np.unique(np.concatenate([eta_cal, eta_test])).size != m + n:
            raise ValueError("All tie keys across calibration and test slots must be unique.")
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    sorted_cal = sorted(zip(cal.tolist(), eta_cal.tolist(), strict=True))
    counts = [1 + bisect_left(sorted_cal, (s, k)) for s, k in zip(test.tolist(), eta_test.tolist(), strict=True)]
    return np.asarray(counts, dtype=np.float64) / float(m + 1)


def bh_select(pvalues: ArrayLike, q: float) -> IndexArray:
    """Run step-up Benjamini-Hochberg selection and return sorted 0-based indices."""
    reject_guarded(pvalues, q, context="bh_select")
    q_f = validate_probability(q, "q", open_low=True, open_high=False)
    p = _as_finite_1d(pvalues, "pvalues", allow_empty=True)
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
    cap = _non_bool_int(capacity, "capacity", minimum=0)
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

    def split_batch(
        self, n_pool: int, *, cal_size: int | None = None, unit_ids: Sequence[Hashable] | None = None, allow_duplicate_units: bool = False
    ) -> BatchSplit:
        """Draw a uniform calibration subset and independent tie keys before seeing labels."""
        reject_guarded(n_pool, cal_size, unit_ids, allow_duplicate_units, context="split_batch")
        n = _non_bool_int(n_pool, "n_pool", minimum=2)
        m = min(max(1, round(self.cal_fraction * n)), n - 1) if cal_size is None else _non_bool_int(cal_size, "cal_size", minimum=1)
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
        if isinstance(threshold, bool) or not math.isfinite(float(threshold)):
            raise ValueError(f"threshold must be finite; got {threshold!r}.")
        thresh = float(threshold)

        labels, means, scales = _as_finite_1d(cal_labels, "cal_labels"), _as_finite_1d(pred_means, "pred_means"), _as_finite_1d(pred_scales, "pred_scales")
        if means.size != split.pool_size or scales.size != split.pool_size:
            raise ValueError(f"pred_means and pred_scales must have length {split.pool_size}.")
        if labels.size != split.cal_index.size:
            raise ValueError(f"cal_labels length ({labels.size}) != cal_index ({split.cal_index.size}).")
        if np.any(scales <= 0.0):
            raise ValueError("pred_scales must be strictly positive.")

        cap = int(split.test_index.size) if capacity is None else _non_bool_int(capacity, "capacity", minimum=0)
        cal_i, test_i = split.cal_index, split.test_index
        sign = -1.0 if minimize else 1.0
        pvalues = lexicographic_pvalues(
            sign * (labels - means[cal_i]) / scales[cal_i], sign * (thresh - means[test_i]) / scales[test_i],
            tie_keys_cal=split.tie_keys[cal_i], tie_keys_test=split.tie_keys[test_i],
        )
        discovery_index = np.sort(test_i[bh_select(pvalues, self.q)]).astype(np.intp, copy=False)
        thin_selected = uniform_thin(discovery_index, cap, self.rng)
        rank_cap = min(cap, int(discovery_index.size))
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


__all__ = ["BatchConformalSelector", "BatchSplit", "SelectionResult", "bh_select", "lexicographic_pvalues", "uniform_thin"]
