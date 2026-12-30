"""Shared internal anti-leakage, unit-ID, timestamp, and RNG contracts."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray


class LeakageError(RuntimeError):
    """Raised when guarded diagnostic labels or future timestamps enter calibration or control state."""


class GuardedLabels:
    """Read-only wrapper that blocks held-out diagnostic/oracle labels from model or calibrator code."""

    __array_ufunc__ = None
    __slots__ = ("_data", "_tag")

    def __init__(self, data: ArrayLike, *, tag: str = "diagnostic") -> None:
        if isinstance(data, GuardedLabels):
            raise LeakageError("Nested GuardedLabels cannot be unwrapped outside metrics.")
        arr = np.array(data, copy=True)
        arr.setflags(write=False)
        self._data = arr
        self._tag = str(tag)

    @property
    def tag(self) -> str:
        return self._tag

    def reveal_for_metrics(self) -> NDArray[Any]:
        """Return read-only view exclusively for read-only evaluation functions."""
        return self._data

    def _block(self) -> Any:
        raise LeakageError(
            f"Guarded '{self._tag}' labels cannot enter calibrator, selector, or optimizer state."
        )

    def __array__(self, dtype: DTypeLike | None = None, copy: bool | None = None) -> NDArray[Any]:
        return self._block()  # type: ignore[no-any-return]

    def __getitem__(self, key: Any) -> Any:
        return self._block()

    def __iter__(self) -> Any:
        return self._block()

    def __len__(self) -> int:
        return int(self._block())

    def __float__(self) -> float:
        return float(self._block())

    def __bool__(self) -> bool:
        return bool(self._block())

    def tolist(self) -> Any:
        return self._block()

    def __repr__(self) -> str:
        return f"GuardedLabels(shape={self._data.shape}, dtype={self._data.dtype}, tag={self._tag!r})"


_SAFE_EXACT_TYPES: frozenset[type] = frozenset(
    (int, float, bool, str, bytes, type(None), np.float64, np.float32, np.int64, np.int32, np.bool_)
)


def _raise_guarded(item: GuardedLabels, context: str) -> None:
    where = f" in {context}" if context else ""
    raise LeakageError(
        f"Guarded '{item.tag}' labels cannot enter calibrator, selector, or optimizer state{where}."
    )


def reject_guarded(*values: Any, context: str = "") -> None:
    """Raise LeakageError if any argument (or nested container) holds GuardedLabels."""
    pending: list[Any] | None = None
    for item in values:
        item_type = type(item)
        if item_type in _SAFE_EXACT_TYPES or (item_type is np.ndarray and item.dtype != object):
            continue
        if isinstance(item, GuardedLabels):
            _raise_guarded(item, context)
        if pending is None:
            pending = [item]
        else:
            pending.append(item)
    if pending is None:
        return

    seen_ids: set[int] = set()
    while pending:
        item = pending.pop()
        item_type = type(item)
        if item_type in _SAFE_EXACT_TYPES or (item_type is np.ndarray and item.dtype != object):
            continue
        if isinstance(item, GuardedLabels):
            _raise_guarded(item, context)
        obj_id = id(item)
        if obj_id in seen_ids:
            continue
        if isinstance(item, Mapping):
            seen_ids.add(obj_id)
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (tuple, list, set, frozenset)):
            seen_ids.add(obj_id)
            pending.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            seen_ids.add(obj_id)
            for field in dataclasses.fields(item):
                pending.append(getattr(item, field.name))
        elif isinstance(item, np.ndarray) and item.dtype == object:
            seen_ids.add(obj_id)
            pending.extend(item.flat)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray, range, memoryview)):
            seen_ids.add(obj_id)
            pending.extend(item)


def unwrap_diagnostic_array(values: Any, *, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """Convert raw ArrayLike or GuardedLabels into a NumPy array for read-only diagnostics."""
    raw = values.reveal_for_metrics() if isinstance(values, GuardedLabels) else values
    return np.asarray(raw, dtype=dtype)


def validate_probability(
    value: float,
    name: str = "alpha",
    *,
    open_low: bool = True,
    open_high: bool = True,
) -> float:
    """Validate scalar probability in (0, 1) or [0, 1] and reject GuardedLabels."""
    reject_guarded(value, context=name)
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool.")
    val = float(value)
    low_ok = val > 0.0 if open_low else val >= 0.0
    high_ok = val < 1.0 if open_high else val <= 1.0
    if not (math.isfinite(val) and low_ok and high_ok):
        left = "(" if open_low else "["
        right = ")" if open_high else "]"
        raise ValueError(f"{name} must lie in {left}0, 1{right}; got {value!r}.")
    return val


def check_disjoint_units(
    unit_ids: Sequence[Hashable],
    *,
    seen_units: AbstractSet[Hashable] | None = None,
    allow_duplicates: bool = False,
    context: str = "calibration",
) -> tuple[tuple[Hashable, ...], frozenset[Hashable]]:
    """Validate unit/episode IDs have no intra-split duplicates or cross-split overlap."""
    reject_guarded(unit_ids, context=context)
    if isinstance(unit_ids, (str, bytes)):
        raise TypeError(f"unit_ids for {context} must be a sequence of IDs, not {type(unit_ids).__name__}.")
    ids = tuple(unit_ids)
    unique_ids = frozenset(ids)
    if not allow_duplicates:
        if len(unique_ids) != len(ids):
            raise ValueError(f"Duplicate unit IDs found in {context}; pass allow_duplicates=True to override.")
        if seen_units is not None:
            overlap = unique_ids.intersection(seen_units)
            if overlap:
                raise ValueError(
                    f"Overlapping unit IDs between splits in {context}: {len(overlap)} shared unit(s)."
                )
    return ids, unique_ids


def as_finite_1d(
    values: ArrayLike,
    name: str,
    *,
    allow_empty: bool = False,
    non_negative: bool = False,
) -> NDArray[np.float64]:
    """Validate a finite 1D float64 array (preserving read-only flags) and reject GuardedLabels."""
    reject_guarded(values, context=name)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or (not allow_empty and arr.size == 0) or (arr.size > 0 and not np.all(np.isfinite(arr))):
        kind = "1D" if allow_empty else "non-empty 1D"
        raise ValueError(f"{name} must be a {kind} finite array.")
    if non_negative and arr.size > 0 and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return arr


def as_non_bool_int(value: int | np.integer[Any], name: str, *, minimum: int = 0) -> int:
    """Validate a non-boolean integer >= minimum and reject GuardedLabels."""
    reject_guarded(value, context=name)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def as_finite_float(
    value: Any,
    name: str,
    *,
    allow_inf: bool = False,
    non_negative: bool = False,
) -> float:
    """Validate a non-boolean real scalar float and reject GuardedLabels."""
    reject_guarded(value, context=name)
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool.")
    val = float(value)
    if math.isnan(val) or (not allow_inf and math.isinf(val)):
        raise ValueError(f"{name} must be finite; got {value!r}." if not allow_inf else f"{name} cannot be NaN.")
    if non_negative and val < 0.0:
        raise ValueError(f"{name} must be non-negative; got {value!r}.")
    return val


def extract_datetime_ns(timestamps: ArrayLike, *, name: str = "timestamps") -> NDArray[np.int64] | None:
    """Return exact int64 nanosecond array for datetime64 inputs (rejecting NaT), or None if numeric."""
    reject_guarded(timestamps, context=name)
    raw = np.asarray(timestamps)
    if np.issubdtype(raw.dtype, np.datetime64):
        if np.any(np.isnat(raw)):
            raise ValueError(f"{name} contains NaT entries.")
        return np.asarray(raw.astype("datetime64[ns]").view(np.int64), dtype=np.int64)
    return None


def check_chronological_timestamps(
    timestamps: ArrayLike,
    *,
    strictly_increasing: bool = True,
    name: str = "timestamps",
) -> NDArray[np.float64]:
    """Validate a finite 1D non-empty chronological timestamp vector in float64."""
    reject_guarded(timestamps, context=name)
    raw = np.asarray(timestamps)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    ns_int = extract_datetime_ns(raw, name=name)
    if ns_int is not None:
        if ns_int.size > 1:
            diffs_ns = np.diff(ns_int)
            ok = bool(np.all(diffs_ns > 0)) if strictly_increasing else bool(np.all(diffs_ns >= 0))
            if not ok:
                order_desc = "strictly increasing" if strictly_increasing else "non-decreasing"
                raise ValueError(f"{name} must be {order_desc} to prevent lookahead leakage.")
        return np.asarray((ns_int - ns_int[0]).astype(np.float64), dtype=np.float64)
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if arr.size > 1:
        diffs = np.diff(arr)
        ok = bool(np.all(diffs > 0.0)) if strictly_increasing else bool(np.all(diffs >= 0.0))
        if not ok:
            order_desc = "strictly increasing" if strictly_increasing else "non-decreasing"
            raise ValueError(f"{name} must be {order_desc} to prevent lookahead leakage.")
    return arr


@dataclass(frozen=True, slots=True)
class IsolatedRNGStreams:
    """Three independent PCG64 generators separating optimization, calibration, and diagnostics."""

    optimizer: np.random.Generator
    calibrator: np.random.Generator
    diagnostics: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> IsolatedRNGStreams:
        seed_i = as_non_bool_int(seed, "seed", minimum=0)
        children = np.random.SeedSequence(seed_i).spawn(3)
        return cls(
            optimizer=np.random.default_rng(children[0]),
            calibrator=np.random.default_rng(children[1]),
            diagnostics=np.random.default_rng(children[2]),
        )


def make_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    """Normalize a Generator, integer seed, or None into an isolated numpy Generator."""
    reject_guarded(rng, context="rng")
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError(f"rng must be Generator, int, or None; got {type(rng).__name__}.")


__all__ = [
    "GuardedLabels",
    "IsolatedRNGStreams",
    "LeakageError",
    "as_finite_1d",
    "as_finite_float",
    "as_non_bool_int",
    "check_chronological_timestamps",
    "check_disjoint_units",
    "extract_datetime_ns",
    "make_rng",
    "reject_guarded",
    "unwrap_diagnostic_array",
    "validate_probability",
]
