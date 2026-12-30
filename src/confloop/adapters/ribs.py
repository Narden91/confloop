"""Lazy pyribs quality-diversity adapter (optional extra ``confloop[qd]``)."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike

from confloop._contracts import as_finite_1d, reject_guarded
from confloop.adapters._utils import _require_optional
from confloop.selection import BatchConformalSelector, BatchSplit, SelectionResult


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
        tell_mode: Literal["archive", "full_tell"] = "archive",
    ) -> tuple[Any, SelectionResult]:
        """Run ``scheduler.ask()``, split without leakage, evaluate calibration slice, and select.

        Parameters
        ----------
        tell_selected:
            When ``True`` (requires ``eval_fn``), feed evaluated candidates back to ``scheduler``
            according to ``tell_mode``.
        tell_mode:
            How ``tell_selected=True`` updates ``scheduler``:

            - ``"archive"`` (default): When ``selected_index`` is a strict subset of the asked batch
              and ``scheduler.archive.add`` is available, requires ``(objective, measures)`` 2-tuples
              from ``eval_fn`` and inserts both the evaluated calibration slice and any evaluated
              selected candidates directly via ``scheduler.archive.add(...)`` without calling
              ``scheduler.tell(...)``. Suitable for single-round updates or mock schedulers; does not
              advance stateful ``pyribs.schedulers.Scheduler`` emitter/ask-tell state across rounds.
            - ``"full_tell"``: Requires ``(objective, measures)`` 2-tuples from ``eval_fn``, builds
              full ``ask()``-length objective and measure arrays containing the evaluated calibration
              and selected candidates plus a dominated occupied-cell sentinel for unevaluated indices
              (``min(eval_obj) - 1.0`` placed at ``eval_meas[argmax(eval_obj)]``), and calls
              ``scheduler.tell(full_obj, full_meas)`` without a separate ``archive.add`` call. Use
              ``"full_tell"`` for multi-round ``pyribs.schedulers.Scheduler`` ask/tell loops.
        """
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
            tell_selected,
            tell_mode,
            context="ConformalRibsSelector.ask_select",
        )
        if tell_mode not in ("archive", "full_tell"):
            raise ValueError(f"tell_mode must be 'archive' or 'full_tell'; got {tell_mode!r}.")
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

        cal_solutions: Any | None = None
        eval_cal: Any | None = None
        if eval_fn is not None:
            cal_solutions = sol_arr[split.cal_index]
            eval_cal = eval_fn(cal_solutions)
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
        if tell_selected and eval_fn is not None:
            eval_sel: Any | None = None
            if result.selected_index.size > 0:
                eval_sel = eval_fn(selected_solutions)

            if tell_mode == "full_tell":
                if not (isinstance(eval_cal, tuple) and len(eval_cal) == 2):
                    raise ValueError(
                        "eval_fn must return a (objective, measures) 2-tuple when tell_mode='full_tell'."
                    )
                if eval_sel is not None and not (isinstance(eval_sel, tuple) and len(eval_sel) == 2):
                    raise ValueError(
                        "eval_fn must return a (objective, measures) 2-tuple when tell_mode='full_tell'."
                    )

                n_pool = int(sol_arr.shape[0])
                cal_obj_arr = as_finite_1d(eval_cal[0], "cal_objective")
                cal_meas_arr = np.asarray(eval_cal[1], dtype=np.float64)
                if cal_obj_arr.size != split.cal_index.size:
                    raise ValueError(
                        f"eval_fn calibration objective length ({cal_obj_arr.size}) != {split.cal_index.size}."
                    )
                if cal_meas_arr.ndim == 0 or cal_meas_arr.shape[0] != split.cal_index.size:
                    raise ValueError(
                        f"eval_fn calibration measures shape {cal_meas_arr.shape} incompatible with "
                        f"cal_index size {split.cal_index.size}."
                    )
                if not np.all(np.isfinite(cal_meas_arr)):
                    raise ValueError("eval_fn calibration measures must be finite.")

                full_obj = np.empty(n_pool, dtype=np.float64)
                full_meas = np.empty((n_pool, *cal_meas_arr.shape[1:]), dtype=np.float64)
                full_obj[split.cal_index] = cal_obj_arr
                full_meas[split.cal_index] = cal_meas_arr

                if eval_sel is not None:
                    sel_obj_arr = as_finite_1d(eval_sel[0], "selected_objective")
                    sel_meas_arr = np.asarray(eval_sel[1], dtype=np.float64)
                    if sel_obj_arr.size != result.selected_index.size:
                        raise ValueError(
                            f"eval_fn selected objective length ({sel_obj_arr.size}) != "
                            f"{result.selected_index.size}."
                        )
                    if sel_meas_arr.shape != (result.selected_index.size, *cal_meas_arr.shape[1:]):
                        raise ValueError(
                            f"eval_fn selected measures shape {sel_meas_arr.shape} incompatible with "
                            f"calibration measures shape {cal_meas_arr.shape}."
                        )
                    if not np.all(np.isfinite(sel_meas_arr)):
                        raise ValueError("eval_fn selected measures must be finite.")
                    full_obj[result.selected_index] = sel_obj_arr
                    full_meas[result.selected_index] = sel_meas_arr
                    eval_obj = np.concatenate([cal_obj_arr, sel_obj_arr])
                    eval_meas = np.concatenate([cal_meas_arr, sel_meas_arr], axis=0)
                else:
                    eval_obj = cal_obj_arr
                    eval_meas = cal_meas_arr

                evaluated_mask = np.zeros(n_pool, dtype=bool)
                evaluated_mask[split.cal_index] = True
                if result.selected_index.size > 0:
                    evaluated_mask[result.selected_index] = True
                uneval_mask = ~evaluated_mask
                if np.any(uneval_mask):
                    anchor = int(np.argmax(eval_obj))
                    full_meas[uneval_mask] = eval_meas[anchor]
                    full_obj[uneval_mask] = float(np.min(eval_obj)) - 1.0

                scheduler.tell(full_obj, full_meas)
            else:
                is_subset = int(result.selected_index.size) < int(sol_arr.shape[0])
                archive = getattr(scheduler, "archive", None)
                if is_subset and archive is not None and hasattr(archive, "add"):
                    if not (isinstance(eval_cal, tuple) and len(eval_cal) == 2):
                        raise ValueError(
                            "eval_fn must return a (objective, measures) 2-tuple when adding evaluated "
                            "candidates to scheduler.archive."
                        )
                    if eval_sel is not None:
                        if not (isinstance(eval_sel, tuple) and len(eval_sel) == 2):
                            raise ValueError(
                                "eval_fn must return a (objective, measures) 2-tuple when adding evaluated "
                                "candidates to scheduler.archive."
                            )
                        all_sols = np.concatenate([cal_solutions, selected_solutions], axis=0)
                        all_obj = np.concatenate([np.asarray(eval_cal[0]), np.asarray(eval_sel[0])], axis=0)
                        all_meas = np.concatenate([np.asarray(eval_cal[1]), np.asarray(eval_sel[1])], axis=0)
                    else:
                        all_sols = np.asarray(cal_solutions)
                        all_obj = np.asarray(eval_cal[0])
                        all_meas = np.asarray(eval_cal[1])
                    archive.add(all_sols, all_obj, all_meas)
                elif eval_sel is not None:
                    if isinstance(eval_sel, tuple) and len(eval_sel) == 2:
                        scheduler.tell(eval_sel[0], eval_sel[1])
                    else:
                        scheduler.tell(eval_sel, None)

        return selected_solutions, result


__all__ = ["ConformalRibsSelector"]
