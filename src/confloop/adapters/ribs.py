"""Lazy pyribs quality-diversity adapter (optional extra ``confloop[qd]``)."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Hashable, Sequence
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike

from confloop._contracts import as_finite_1d, reject_guarded
from confloop.selection import BatchConformalSelector, BatchSplit, SelectionResult


def _require_optional(pkg: str, extra: str) -> Any:
    try:
        return importlib.import_module(pkg)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency {pkg!r} is required for this adapter. "
            f'Install it with: pip install "confloop[{extra}]"'
        ) from exc


class _RibsSchedulerProtocol(Protocol):
    def ask(self) -> Any: ...

    def tell(self, objective: Any, measures: Any, **fields: Any) -> Any: ...


class ConformalRibsSelector:
    """Thin conformal batch selection wrapper for pyribs ask/tell cycles."""

    def __init__(
        self,
        selector: BatchConformalSelector | None = None,
        *,
        q: float = 0.2,
        cal_fraction: float = 0.5,
        rng: np.random.Generator | int | None = None,
    ) -> None:
        reject_guarded(selector, q, cal_fraction, rng, context="ConformalRibsSelector.__init__")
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

    def select_batch(
        self,
        pred_means: ArrayLike,
        pred_scales: ArrayLike,
        cal_labels: ArrayLike,
        split: BatchSplit,
        *,
        threshold: float,
        capacity: int | None = None,
        strategy: Literal["thin", "rank", "full"] = "thin",
        minimize: bool = True,
    ) -> SelectionResult:
        """Select candidates from a pre-split pool using pyribs surrogate predictions."""
        _require_optional("ribs", "qd")
        reject_guarded(
            pred_means,
            pred_scales,
            cal_labels,
            split,
            threshold,
            capacity,
            strategy,
            minimize,
            context="ConformalRibsSelector.select_batch",
        )
        return self.selector.select_after_cal(
            split,
            cal_labels=cal_labels,
            pred_means=pred_means,
            pred_scales=pred_scales,
            threshold=threshold,
            capacity=capacity,
            strategy=strategy,
            minimize=minimize,
        )

    def ask_select(
        self,
        scheduler: _RibsSchedulerProtocol,
        score_fn: Callable[[Any], tuple[ArrayLike, ArrayLike]],
        eval_fn: Callable[[Any], Any] | None = None,
        *,
        cal_labels: ArrayLike | None = None,
        threshold: float,
        capacity: int | None = None,
        strategy: Literal["thin", "rank", "full"] = "thin",
        minimize: bool = True,
        unit_ids: Sequence[Hashable] | None = None,
        cal_size: int | None = None,
        allow_duplicate_units: bool = False,
        tell_selected: bool = False,
    ) -> tuple[Any, SelectionResult]:
        """Run ``scheduler.ask()``, split without leakage, evaluate calibration slice, and select."""
        _require_optional("ribs", "qd")
        reject_guarded(
            cal_labels,
            threshold,
            capacity,
            strategy,
            minimize,
            unit_ids,
            cal_size,
            allow_duplicate_units,
            context="ConformalRibsSelector.ask_select",
        )
        if (eval_fn is None) == (cal_labels is None):
            raise ValueError("Provide exactly one of eval_fn or cal_labels.")
        if tell_selected and eval_fn is None:
            raise ValueError("tell_selected=True requires eval_fn.")

        solutions = scheduler.ask()
        sol_arr = np.asarray(solutions)
        if sol_arr.ndim == 0 or sol_arr.shape[0] < 2:
            raise ValueError(f"scheduler.ask() must return at least 2 candidates; got shape {sol_arr.shape}.")

        pred_means, pred_scales = score_fn(solutions)
        split = self.split_batch(
            int(sol_arr.shape[0]),
            cal_size=cal_size,
            unit_ids=unit_ids,
            allow_duplicate_units=allow_duplicate_units,
        )

        if eval_fn is not None:
            eval_cal = eval_fn(sol_arr[split.cal_index])
            raw_cal_obj = eval_cal[0] if isinstance(eval_cal, tuple) and len(eval_cal) == 2 else eval_cal
            cal_obj = as_finite_1d(raw_cal_obj, "cal_labels")
        else:
            assert cal_labels is not None
            cal_obj = as_finite_1d(cal_labels, "cal_labels")

        result = self.select_batch(
            pred_means,
            pred_scales,
            cal_obj,
            split,
            threshold=threshold,
            capacity=capacity,
            strategy=strategy,
            minimize=minimize,
        )

        selected_solutions = sol_arr[result.selected_index]
        if tell_selected and eval_fn is not None and result.selected_index.size > 0:
            eval_sel = eval_fn(selected_solutions)
            if isinstance(eval_sel, tuple) and len(eval_sel) == 2:
                scheduler.tell(eval_sel[0], eval_sel[1])
            else:
                scheduler.tell(eval_sel, None)

        return selected_solutions, result


__all__ = ["ConformalRibsSelector"]
