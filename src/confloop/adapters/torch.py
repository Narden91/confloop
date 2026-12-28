"""Lazy PyTorch ensemble and Mondrian adapter (optional extra ``confloop[torch]``)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from confloop._contracts import as_finite_1d, as_finite_float, reject_guarded
from confloop.adapters._utils import _require_optional
from confloop.cascade import GuardBandDeferral, GuardDecision
from confloop.mondrian import MondrianHorizonCalibrator


def _detach_to_numpy(value: Any) -> tuple[NDArray[np.float64], Any | None, Any | None]:
    device = getattr(value, "device", None)
    dtype = getattr(value, "dtype", None)
    cur = value.detach() if hasattr(value, "detach") else value
    cur = cur.cpu() if hasattr(cur, "cpu") else cur
    if hasattr(cur, "numpy"):
        if dtype is not None and "bfloat16" in str(dtype).lower() and hasattr(cur, "float"):
            cur = cur.float()
        arr = cur.numpy()
    else:
        arr = cur
    return np.asarray(arr, dtype=np.float64), device, dtype


def torch_ensemble_guard(
    guard: GuardBandDeferral,
    ensemble_preds: Any,
    q_cal: float,
    *,
    mean_pred: Any = None,
) -> GuardDecision | list[GuardDecision]:
    """Evaluate JCGM 101/106 guard-band decisions on PyTorch ensemble samples without 1/sqrt(T) shrinkage."""
    _require_optional("torch", "torch")
    reject_guarded(guard, ensemble_preds, q_cal, mean_pred, context="torch_ensemble_guard")
    arr, _, _ = _detach_to_numpy(ensemble_preds)
    if arr.ndim == 1:
        mp: float | None
        if mean_pred is None:
            mp = None
        else:
            mp_np, _, _ = _detach_to_numpy(mean_pred)
            if mp_np.ndim != 0:
                raise ValueError(f"mean_pred must be scalar for 1D ensemble_preds; got shape {mp_np.shape}.")
            mp = as_finite_float(float(mp_np), "mean_pred")
        return guard.decide_from_samples(arr, q_cal, mean_pred=mp)

    if arr.ndim == 2:
        n_members, n_items = arr.shape
        if n_members < 2 or n_items < 1:
            raise ValueError(f"2D ensemble_preds must have shape (T>=2, n>=1); got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("ensemble_preds must contain only finite values.")
        q_f = as_finite_float(q_cal, "q_cal", allow_inf=True, non_negative=True)
        mids: NDArray[np.float64]
        if mean_pred is None:
            mids = np.mean(arr, axis=0, dtype=np.float64)
        else:
            mp_np, _, _ = _detach_to_numpy(mean_pred)
            if mp_np.ndim == 0:
                mids = np.full(n_items, as_finite_float(float(mp_np), "mean_pred"), dtype=np.float64)
            else:
                mids = as_finite_1d(mp_np, "mean_pred")
                if mids.size != n_items:
                    raise ValueError(f"mean_pred length ({mids.size}) must match batch columns ({n_items}).")
        stds = np.std(arr, axis=0, ddof=1, dtype=np.float64)
        if math.isinf(q_f):
            lo_arr = np.full(n_items, -math.inf, dtype=np.float64)
            hi_arr = np.full(n_items, math.inf, dtype=np.float64)
        else:
            hw = q_f * stds
            lo_arr = mids - hw
            hi_arr = mids + hw
        batch = guard.decide_batch(lo_arr, hi_arr, u_ai=stds)
        u_ref = guard.u_ref
        return [
            GuardDecision(dec, lo, hi, u_ai_v, u_ref, tur, s_lo, s_hi)
            for dec, lo, hi, u_ai_v, tur, s_lo, s_hi in zip(
                batch["decisions"].tolist(),
                batch["lower"].tolist(),
                batch["upper"].tolist(),
                stds.tolist(),
                batch["tur"].tolist(),
                batch["straddles_low"].tolist(),
                batch["straddles_high"].tolist(),
                strict=True,
            )
        ]

    raise ValueError(f"ensemble_preds must be 1D (T,) or 2D (T, n); got shape {arr.shape}.")


def torch_mondrian_intervals(
    calibrator: MondrianHorizonCalibrator,
    horizon: int,
    pred_returns: Any,
    raw_spreads: Any,
    *,
    unit_ids: Sequence[Hashable] | None = None,
    allow_overlapping_units: bool = False,
) -> tuple[Any, Any]:
    """Compute Mondrian prediction intervals and return PyTorch tensors preserving device and dtype."""
    torch_mod = _require_optional("torch", "torch")
    reject_guarded(
        calibrator,
        horizon,
        pred_returns,
        raw_spreads,
        unit_ids,
        context="torch_mondrian_intervals",
    )
    preds_np, pred_device, pred_dtype = _detach_to_numpy(pred_returns)
    spreads_np, _, _ = _detach_to_numpy(raw_spreads)
    lo_np, hi_np = calibrator.predict_interval(
        horizon,
        preds_np,
        spreads_np,
        unit_ids=unit_ids,
        allow_overlapping_units=allow_overlapping_units,
    )
    kwargs: dict[str, Any] = {}
    if pred_dtype is not None:
        kwargs["dtype"] = pred_dtype
    if pred_device is not None:
        kwargs["device"] = pred_device
    return torch_mod.as_tensor(lo_np, **kwargs), torch_mod.as_tensor(hi_np, **kwargs)


__all__ = ["torch_ensemble_guard", "torch_mondrian_intervals"]
