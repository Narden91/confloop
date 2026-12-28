"""Lazy PyTorch ensemble and Mondrian adapter (optional extra ``confloop[torch]``)."""

from __future__ import annotations

import importlib
from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from confloop._contracts import as_finite_1d, as_finite_float, reject_guarded
from confloop.cascade import GuardBandDeferral, GuardDecision
from confloop.mondrian import MondrianHorizonCalibrator


def _require_optional(pkg: str, extra: str) -> Any:
    try:
        return importlib.import_module(pkg)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency {pkg!r} is required for this adapter. "
            f'Install it with: pip install "confloop[{extra}]"'
        ) from exc


def _detach_to_numpy(value: Any) -> tuple[NDArray[np.float64], Any | None, Any | None]:
    device = getattr(value, "device", None)
    dtype = getattr(value, "dtype", None)
    cur = value.detach() if hasattr(value, "detach") else value
    cur = cur.cpu() if hasattr(cur, "cpu") else cur
    arr = cur.numpy() if hasattr(cur, "numpy") else cur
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
        means_list: list[float | None]
        if mean_pred is None:
            means_list = [None] * n_items
        else:
            mp_np, _, _ = _detach_to_numpy(mean_pred)
            if mp_np.ndim == 0:
                scalar_mp = as_finite_float(float(mp_np), "mean_pred")
                means_list = [scalar_mp] * n_items
            else:
                mp_1d = as_finite_1d(mp_np, "mean_pred")
                if mp_1d.size != n_items:
                    raise ValueError(f"mean_pred length ({mp_1d.size}) must match batch columns ({n_items}).")
                means_list = [float(v) for v in mp_1d]
        return [
            guard.decide_from_samples(arr[:, col], q_cal, mean_pred=means_list[col])
            for col in range(n_items)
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
