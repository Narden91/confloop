"""Lazy BoTorch posterior adapter (optional extra ``confloop[bo]``)."""

from __future__ import annotations

import importlib
from collections.abc import Hashable, Sequence
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import reject_guarded
from confloop.selection import BatchConformalSelector, BatchSplit, SelectionResult


def _require_optional(pkg: str, extra: str) -> Any:
    try:
        return importlib.import_module(pkg)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency {pkg!r} is required for this adapter. "
            f'Install it with: pip install "confloop[{extra}]"'
        ) from exc


class _TensorLike(Protocol):
    def detach(self) -> _TensorLike: ...

    def cpu(self) -> _TensorLike: ...

    def numpy(self) -> Any: ...

    def clamp_min(self, min: float) -> _TensorLike: ...

    def sqrt(self) -> _TensorLike: ...


class _BoTorchPosteriorProtocol(Protocol):
    @property
    def mean(self) -> _TensorLike: ...

    @property
    def variance(self) -> _TensorLike: ...


def _extract_1d_posterior(tensor_like: _TensorLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(tensor_like.detach().cpu().numpy(), dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise ValueError(f"{name} must be single-output (trailing dim == 1); got shape {arr.shape}.")
        return arr[:, 0]
    if arr.ndim == 3:
        if arr.shape[0] != 1 or arr.shape[2] != 1:
            raise ValueError(f"{name} with 3 dims must have shape (1, n, 1); got shape {arr.shape}.")
        return arr[0, :, 0]
    raise ValueError(f"{name} must have shape (n,), (n, 1), or (1, n, 1); got shape {arr.shape}.")


def botorch_posterior_select(
    posterior: _BoTorchPosteriorProtocol,
    selector: BatchConformalSelector,
    split: BatchSplit,
    *,
    cal_labels: ArrayLike,
    threshold: float,
    capacity: int | None = None,
    strategy: Literal["thin", "rank", "full"] = "thin",
    minimize: bool = True,
) -> SelectionResult:
    """Detach BoTorch posterior mean/std to 1D NumPy arrays and run conformal batch selection."""
    _require_optional("botorch", "bo")
    reject_guarded(
        posterior,
        selector,
        split,
        cal_labels,
        threshold,
        capacity,
        strategy,
        minimize,
        context="botorch_posterior_select",
    )
    means = _extract_1d_posterior(posterior.mean, "posterior.mean")
    stds = _extract_1d_posterior(posterior.variance.clamp_min(1e-12).sqrt(), "posterior.variance")
    return selector.select_after_cal(
        split,
        cal_labels=cal_labels,
        pred_means=means,
        pred_scales=stds,
        threshold=threshold,
        capacity=capacity,
        strategy=strategy,
        minimize=minimize,
    )


class BoTorchConformalSelector:
    """Conformal batch selector operating directly on BoTorch posteriors."""

    def __init__(
        self,
        selector: BatchConformalSelector | None = None,
        *,
        q: float = 0.2,
        cal_fraction: float = 0.5,
        rng: np.random.Generator | int | None = None,
    ) -> None:
        reject_guarded(selector, q, cal_fraction, rng, context="BoTorchConformalSelector.__init__")
        self.selector = (
            selector
            if selector is not None
            else BatchConformalSelector(q=q, cal_fraction=cal_fraction, rng=rng)
        )

    def split_batch(
        self,
        n_pool: int,
        *,
        cal_size: int | None = None,
        unit_ids: Sequence[Hashable] | None = None,
        allow_duplicate_units: bool = False,
    ) -> BatchSplit:
        """Draw a unit-isolated calibration/test split before evaluating candidates."""
        return self.selector.split_batch(
            n_pool,
            cal_size=cal_size,
            unit_ids=unit_ids,
            allow_duplicate_units=allow_duplicate_units,
        )

    def select_posterior(
        self,
        posterior: _BoTorchPosteriorProtocol,
        split: BatchSplit,
        *,
        cal_labels: ArrayLike,
        threshold: float,
        capacity: int | None = None,
        strategy: Literal["thin", "rank", "full"] = "thin",
        minimize: bool = True,
    ) -> SelectionResult:
        """Select candidates from a BoTorch posterior over a pre-split candidate pool."""
        return botorch_posterior_select(
            posterior,
            self.selector,
            split,
            cal_labels=cal_labels,
            threshold=threshold,
            capacity=capacity,
            strategy=strategy,
            minimize=minimize,
        )


__all__ = ["BoTorchConformalSelector", "botorch_posterior_select"]
