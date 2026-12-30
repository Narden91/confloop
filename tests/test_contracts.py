"""Unit and property tests for confloop.contracts and confloop._contracts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import confloop.contracts as public_contracts
from confloop import _contracts
from confloop._contracts import (
    as_finite_1d,
    as_finite_float,
    as_non_bool_int,
    extract_datetime_ns,
)
from confloop.contracts import (
    GuardedLabels,
    IsolatedRNGStreams,
    LeakageError,
    check_chronological_timestamps,
    check_disjoint_units,
    reject_guarded,
)


class _CustomSequence(Sequence[Any]):
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __getitem__(self, index: int | slice) -> Any:
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)


@dataclass(frozen=True, slots=True)
class _NestedBox:
    payload: Any
    note: str = "ok"


@dataclass
class _CyclicNode:
    child: Any = None


def test_public_contracts_exports() -> None:
    expected = {
        "GuardedLabels",
        "IsolatedRNGStreams",
        "LeakageError",
        "check_chronological_timestamps",
        "check_disjoint_units",
        "reject_guarded",
    }
    assert set(public_contracts.__all__) == expected
    assert public_contracts.GuardedLabels is _contracts.GuardedLabels
    assert public_contracts.IsolatedRNGStreams is _contracts.IsolatedRNGStreams
    assert public_contracts.LeakageError is _contracts.LeakageError
    assert public_contracts.check_chronological_timestamps is _contracts.check_chronological_timestamps
    assert public_contracts.check_disjoint_units is _contracts.check_disjoint_units
    assert public_contracts.reject_guarded is _contracts.reject_guarded


def test_datetime64_ns_2026_one_ns_precision_and_nat() -> None:
    base = np.datetime64("2026-06-15T12:34:56.000000000", "ns")
    ts_1ns = base + np.array([0, 1, 2, 3], dtype="timedelta64[ns]")
    # Confirm float64 casts of raw epoch nanoseconds collide at 2026+
    raw_ns = ts_1ns.view(np.int64)
    assert raw_ns.astype(np.float64)[0] == raw_ns.astype(np.float64)[1]

    ns_out = extract_datetime_ns(ts_1ns)
    assert ns_out is not None
    assert ns_out.dtype == np.int64
    np.testing.assert_array_equal(ns_out, raw_ns)

    rel = check_chronological_timestamps(ts_1ns, strictly_increasing=True)
    np.testing.assert_array_equal(rel, np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64))

    # Duplicate at 1 ns fails strict ordering but passes non-decreasing
    ts_dup = base + np.array([0, 1, 1, 2], dtype="timedelta64[ns]")
    with pytest.raises(ValueError, match="strictly increasing"):
        check_chronological_timestamps(ts_dup, strictly_increasing=True)
    rel_dup = check_chronological_timestamps(ts_dup, strictly_increasing=False)
    np.testing.assert_array_equal(rel_dup, np.array([0.0, 1.0, 1.0, 2.0], dtype=np.float64))

    # Decreasing by 1 ns fails both modes
    ts_dec = base + np.array([0, 2, 1, 3], dtype="timedelta64[ns]")
    with pytest.raises(ValueError, match="non-decreasing"):
        check_chronological_timestamps(ts_dec, strictly_increasing=False)

    # NaT rejected in both extract_datetime_ns and check_chronological_timestamps
    ts_nat = np.array([base, np.datetime64("NaT", "ns")])
    with pytest.raises(ValueError, match="NaT"):
        extract_datetime_ns(ts_nat)
    with pytest.raises(ValueError, match="NaT"):
        check_chronological_timestamps(ts_nat)

    # Numeric timestamps return None from extract_datetime_ns
    assert extract_datetime_ns(np.array([1.0, 2.0, 3.0])) is None
    assert extract_datetime_ns([1, 2, 3]) is None


def test_reject_guarded_nested_and_cyclic_containers() -> None:
    guarded = GuardedLabels(np.array([1.0, 2.0]), tag="secret")

    # Clean nested structures pass (including cyclic clean structures and large range)
    clean_list: list[Any] = [1, {"k": _NestedBox(payload=_CustomSequence([1, 2, 3]))}, range(10**9)]
    clean_list.append(clean_list)
    clean_dict: dict[str, Any] = {}
    clean_dict["self"] = clean_dict
    clean_node = _CyclicNode()
    clean_node.child = clean_node
    clean_obj_arr = np.empty(2, dtype=object)
    clean_obj_arr[0] = clean_list
    clean_obj_arr[1] = clean_node
    reject_guarded(clean_list, clean_dict, clean_node, clean_obj_arr, "safe_str", b"safe_bytes")

    # Guarded inside dataclass, object-dtype ndarray, custom Sequence, Mapping key/value, and cyclic list
    obj_arr = np.empty((2, 1), dtype=object)
    obj_arr[0, 0] = "ok"
    obj_arr[1, 0] = guarded

    cyc_with_guarded: list[Any] = []
    cyc_with_guarded.append(cyc_with_guarded)
    cyc_with_guarded.append(guarded)

    containers: list[Any] = [
        _NestedBox(payload={"inner": (1, guarded)}),
        obj_arr,
        _CustomSequence([_NestedBox(payload=guarded)]),
        {guarded: 1},  # type: ignore[dict-item]
        {"val": _CustomSequence([guarded])},
        cyc_with_guarded,
    ]
    for bad in containers:
        with pytest.raises(LeakageError):
            reject_guarded(bad, context="unit_test")


def test_consolidated_validators() -> None:
    ro = np.array([0.0, 1.5, 2.5], dtype=np.float64)
    ro.setflags(write=False)
    out = as_finite_1d(ro, "ro", non_negative=True)
    assert out.flags.writeable is False
    np.testing.assert_array_equal(out, ro)

    empty = as_finite_1d([], "empty", allow_empty=True)
    assert empty.shape == (0,)
    with pytest.raises(ValueError, match="non-empty"):
        as_finite_1d([], "empty")
    with pytest.raises(ValueError, match="non-negative"):
        as_finite_1d([-0.1, 1.0], "neg", non_negative=True)
    with pytest.raises(ValueError, match="finite"):
        as_finite_1d([1.0, math.nan], "nan")
    with pytest.raises(ValueError, match="finite"):
        as_finite_1d([[1.0, 2.0]], "mat")

    assert as_non_bool_int(3, "k", minimum=1) == 3
    assert as_non_bool_int(np.int64(5), "k", minimum=0) == 5
    for bad_int in (True, False, 1.5, -1, "3"):
        with pytest.raises(ValueError, match="integer"):
            as_non_bool_int(bad_int, "k", minimum=0)  # type: ignore[arg-type]

    assert as_finite_float(2, "x", non_negative=True) == 2.0
    assert math.isinf(as_finite_float(math.inf, "x", allow_inf=True))
    with pytest.raises(ValueError, match="not bool"):
        as_finite_float(True, "x")
    with pytest.raises(ValueError, match="finite"):
        as_finite_float(math.inf, "x")
    with pytest.raises(ValueError, match="cannot be NaN"):
        as_finite_float(math.nan, "x", allow_inf=True)
    with pytest.raises(ValueError, match="non-negative"):
        as_finite_float(-1e-6, "x", non_negative=True)

    guarded = GuardedLabels(np.array([1.0]))
    with pytest.raises(LeakageError):
        as_finite_1d(guarded, "g")
    with pytest.raises(LeakageError):
        as_non_bool_int(guarded, "g")  # type: ignore[arg-type]
    with pytest.raises(LeakageError):
        as_finite_float(guarded, "g")


@given(seed=st.integers(min_value=0, max_value=2**31 - 1))
@settings(max_examples=25, deadline=None)
def test_isolated_rng_streams_determinism_and_independence(seed: int) -> None:
    s1 = IsolatedRNGStreams.from_seed(seed)
    s2 = IsolatedRNGStreams.from_seed(seed)

    # Mutating diagnostics stream leaves optimizer and calibrator identical
    _ = s1.diagnostics.normal(size=32)
    opt_1 = s1.optimizer.random(16)
    opt_2 = s2.optimizer.random(16)
    cal_1 = s1.calibrator.random(16)
    cal_2 = s2.calibrator.random(16)
    np.testing.assert_array_equal(opt_1, opt_2)
    np.testing.assert_array_equal(cal_1, cal_2)
    # Three child streams must be distinct
    assert not np.array_equal(opt_2, cal_2)
    assert not np.array_equal(cal_2, s2.diagnostics.random(16))


def test_isolated_rng_streams_rejects_bool_and_negative_seed() -> None:
    for bad_seed in (True, False, -1):
        with pytest.raises((ValueError, TypeError)):
            IsolatedRNGStreams.from_seed(bad_seed)


@given(deltas=st.lists(st.integers(min_value=1, max_value=10_000), min_size=2, max_size=20))
@settings(max_examples=30, deadline=None)
def test_chronological_timestamps_datetime64_property(deltas: list[int]) -> None:
    base = np.datetime64("2026-01-01T00:00:00.000000000", "ns")
    offsets = np.cumsum(np.array([0, *deltas], dtype=np.int64))
    ts = base + offsets.astype("timedelta64[ns]")
    rel = check_chronological_timestamps(ts, strictly_increasing=True)
    np.testing.assert_array_equal(rel, offsets.astype(np.float64))

    # Reversing last two entries breaks strict monotonicity
    ts_bad = ts.copy()
    ts_bad[-1], ts_bad[-2] = ts_bad[-2], ts_bad[-1]
    with pytest.raises(ValueError, match="strictly increasing"):
        check_chronological_timestamps(ts_bad, strictly_increasing=True)

    ids, uniq = check_disjoint_units(list(range(len(ts))), seen_units=frozenset({-1}))
    assert len(ids) == len(uniq) == len(ts)
