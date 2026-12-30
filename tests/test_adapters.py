"""Tests for lazy optional ecosystem adapters under confloop.adapters."""

from __future__ import annotations

import builtins
import subprocess
import sys
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from confloop import (
    BatchConformalSelector,
    GuardBandDeferral,
    MondrianHorizonCalibrator,
)
from confloop.contracts import GuardedLabels, LeakageError


def _block_packages(monkeypatch: pytest.MonkeyPatch, blocked: set[str]) -> None:
    for pkg in list(sys.modules):
        if pkg.split(".", 1)[0] in blocked:
            monkeypatch.delitem(sys.modules, pkg, raising=False)
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".", 1)[0] in blocked:
            raise ImportError(f"Blocked optional module: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_adapters_package_has_zero_eager_imports() -> None:
    script = """
import sys
import confloop.adapters
for mod in ("ribs", "botorch", "gpytorch", "sklearn", "torch", "pandas",
            "confloop.adapters.ribs", "confloop.adapters.botorch",
            "confloop.adapters.sklearn", "confloop.adapters.torch"):
    assert mod not in sys.modules, f"{mod} unexpectedly imported"
print("LAZY_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=30)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "LAZY_OK" in proc.stdout


@pytest.mark.parametrize(
    ("pkg", "extra", "adapter_mod"),
    [
        ("ribs", "qd", "ribs"),
        ("botorch", "bo", "botorch"),
        ("sklearn", "sk", "sklearn"),
        ("torch", "torch", "torch"),
    ],
)
def test_adapters_missing_extra_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
    pkg: str,
    extra: str,
    adapter_mod: str,
) -> None:
    _block_packages(monkeypatch, {pkg})

    if adapter_mod == "ribs":
        from confloop.adapters.ribs import ConformalRibsSelector

        sel = ConformalRibsSelector(rng=0)
        sp = sel.split_batch(10)
        with pytest.raises(ImportError, match=rf'pip install "confloop\[{extra}\]"'):
            sel.select_batch(np.zeros(10), np.ones(10), np.zeros(sp.cal_index.size), sp, threshold=0.0)

    elif adapter_mod == "botorch":
        from confloop.adapters.botorch import BoTorchConformalSelector

        sel = BoTorchConformalSelector(rng=0)
        sp = sel.split_batch(10)
        with pytest.raises(ImportError, match=rf'pip install "confloop\[{extra}\]"'):
            sel.select_posterior(object(), sp, cal_labels=np.zeros(sp.cal_index.size), threshold=0.0)  # type: ignore[arg-type]

    elif adapter_mod == "sklearn":
        from confloop.adapters.sklearn import ConformalSklearnRegressor

        class _DummyEst:
            def fit(self, X: Any, y: Any, **kwargs: Any) -> Any:
                return self

            def predict(self, X: Any, **kwargs: Any) -> Any:
                return np.zeros(len(X))

        reg = ConformalSklearnRegressor(_DummyEst())
        with pytest.raises(ImportError, match=rf'pip install "confloop\[{extra}\]"'):
            reg.fit(np.zeros((10, 2)), np.zeros(10))

    elif adapter_mod == "torch":
        from confloop.adapters.torch import torch_ensemble_guard, torch_mondrian_intervals

        guard = GuardBandDeferral(-1.0, 1.0)
        with pytest.raises(ImportError, match=rf'pip install "confloop\[{extra}\]"'):
            torch_ensemble_guard(guard, np.zeros(4), q_cal=1.0)
        with pytest.raises(ImportError, match=rf'pip install "confloop\[{extra}\]"'):
            torch_mondrian_intervals(MondrianHorizonCalibrator(), 1, np.zeros(4), np.ones(4))


def test_ribs_adapter_ask_select_and_unit_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ribs", types.ModuleType("ribs"))
    from confloop.adapters.ribs import ConformalRibsSelector

    class _FakeScheduler:
        def __init__(self, candidates: np.ndarray) -> None:
            self._candidates = candidates
            self.told: list[tuple[np.ndarray, np.ndarray]] = []

        def ask(self) -> np.ndarray:
            return self._candidates

        def tell(self, objective: Any, measures: Any, **fields: Any) -> None:
            self.told.append((np.asarray(objective), np.asarray(measures)))

    rng = np.random.default_rng(11)
    cands = rng.normal(size=(30, 2))
    sched = _FakeScheduler(cands)
    ribs_sel = ConformalRibsSelector(q=0.2, cal_fraction=0.5, rng=11)

    eval_calls = 0

    def score_fn(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x[:, 0], np.full(len(x), 0.2)

    def eval_fn(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal eval_calls
        eval_calls += 1
        return x[:, 0] - 0.1, x

    selected_cands, res = ribs_sel.ask_select(
        sched,
        score_fn,
        eval_fn,
        threshold=0.0,
        capacity=3,
        unit_ids=[f"u_{i}" for i in range(30)],
        tell_selected=True,
    )
    assert selected_cands.shape[0] == res.selected_index.size
    assert res.selected_index.size <= 3
    # eval_fn was called on calibration slice, and optionally on selected subset (never unsplit test labels)
    assert eval_calls in (1, 2)
    if res.selected_index.size > 0:
        assert len(sched.told) == 1
        assert sched.told[0][0].shape == (res.selected_index.size,)

    # _FakeScheduler (no .archive) skips tell when selected_index.size == 0 without UnboundLocalError
    sched_empty = _FakeScheduler(cands)
    sel_empty_obj = ConformalRibsSelector(q=0.2, cal_fraction=0.5, rng=11)
    empty_cands, empty_res = sel_empty_obj.ask_select(
        sched_empty,
        score_fn,
        eval_fn,
        threshold=-100.0,
        capacity=3,
        tell_selected=True,
    )
    assert empty_res.selected_index.size == 0
    assert empty_cands.shape[0] == 0
    assert len(sched_empty.told) == 0

    # Real pyribs Scheduler exposes .archive.add() and rejects subset-length tell() or consecutive ask()
    class _FakeArchive:
        def __init__(self) -> None:
            self.added: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            self.cells: dict[tuple[int, ...], tuple[float, np.ndarray]] = {}

        def add(self, sol: Any, obj: Any, meas: Any) -> None:
            s_arr = np.asarray(sol)
            o_arr = np.asarray(obj)
            m_arr = np.asarray(meas)
            self.added.append((s_arr, o_arr, m_arr))
            for s_row, o_val, m_row in zip(s_arr, o_arr, m_arr, strict=True):
                key = tuple(np.round(m_row, 6).tolist())
                prev = self.cells.get(key)
                if prev is None or float(o_val) > prev[0]:
                    self.cells[key] = (float(o_val), s_row)

    class _StrictPyribsScheduler:
        def __init__(self, candidates: np.ndarray) -> None:
            self._candidates = candidates
            self.archive = _FakeArchive()
            self._last_called: str | None = None
            self.told_batches: list[tuple[np.ndarray, np.ndarray]] = []

        def ask(self) -> np.ndarray:
            if self._last_called == "ask":
                raise RuntimeError("ask() called twice without tell()")
            self._last_called = "ask"
            return self._candidates

        def tell(self, objective: Any, measures: Any, **fields: Any) -> None:
            o_arr = np.asarray(objective, dtype=np.float64)
            m_arr = np.asarray(measures, dtype=np.float64)
            if len(o_arr) != len(self._candidates) or len(m_arr) != len(self._candidates):
                raise ValueError("tell() expects full ask() batch length")
            if not (np.all(np.isfinite(o_arr)) and np.all(np.isfinite(m_arr))):
                raise ValueError("tell() rejects NaN/inf")
            self._last_called = "tell"
            self.told_batches.append((o_arr, m_arr))
            self.archive.add(self._candidates, o_arr, m_arr)

    # 1) tell_mode="archive" routes BOTH cal and selected solutions via archive.add()
    strict_sched = _StrictPyribsScheduler(cands)
    ribs_strict = ConformalRibsSelector(q=0.2, cal_fraction=0.5, rng=11)
    sel_strict, _res_strict = ribs_strict.ask_select(
        strict_sched,
        score_fn,
        eval_fn,
        threshold=0.0,
        capacity=3,
        tell_selected=True,
        tell_mode="archive",
    )
    assert len(strict_sched.archive.added) == 1
    assert strict_sched.archive.added[0][0].shape[0] == 15 + sel_strict.shape[0]
    assert len(strict_sched.told_batches) == 0

    # tell_mode="archive" with selected_index.size == 0 still adds cal solutions safely
    strict_empty = _StrictPyribsScheduler(cands)
    ribs_strict_empty = ConformalRibsSelector(q=0.2, cal_fraction=0.5, rng=11)
    sel_s_empty, res_s_empty = ribs_strict_empty.ask_select(
        strict_empty,
        score_fn,
        eval_fn,
        threshold=-100.0,
        capacity=3,
        tell_selected=True,
        tell_mode="archive",
    )
    assert res_s_empty.selected_index.size == 0
    assert sel_s_empty.shape[0] == 0
    assert len(strict_empty.archive.added) == 1
    assert strict_empty.archive.added[0][0].shape[0] == 15

    # 2) tell_mode="full_tell" completes multiple ask/tell rounds with dominated occupied-cell sentinels
    multi_sched = _StrictPyribsScheduler(cands)
    ribs_multi = ConformalRibsSelector(q=0.2, cal_fraction=0.5, rng=17)
    for rnd in range(2):
        sel_r, res_r = ribs_multi.ask_select(
            multi_sched,
            score_fn,
            eval_fn,
            threshold=0.0,
            capacity=3,
            unit_ids=[f"r{rnd}_u_{i}" for i in range(30)],
            tell_selected=True,
            tell_mode="full_tell",
        )
        assert sel_r.shape[0] == res_r.selected_index.size
    assert len(multi_sched.told_batches) == 2
    # Dominated sentinel rows reuse an occupied anchor measure with min_obj - 1.0 -> zero archive pollution
    assert len(multi_sched.archive.cells) <= 30

    with pytest.raises(ValueError, match="tell_mode"):
        ribs_multi.ask_select(
            multi_sched,
            score_fn,
            eval_fn,
            threshold=0.0,
            tell_selected=True,
            tell_mode="bad",  # type: ignore[arg-type]
        )

    # Unit ID leakage across ask rounds raises ValueError
    with pytest.raises(ValueError, match="Overlapping unit IDs"):
        ribs_sel.ask_select(sched, score_fn, eval_fn, threshold=0.0, unit_ids=[f"u_{i}" for i in range(30)])

    # GuardedLabels blocked
    sp = ribs_sel.split_batch(10)
    with pytest.raises(LeakageError):
        ribs_sel.select_batch(
            np.zeros(10),
            np.ones(10),
            GuardedLabels(np.zeros(sp.cal_index.size)),  # type: ignore[arg-type]
            sp,
            threshold=0.0,
        )


def test_botorch_adapter_squeezing_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "botorch", types.ModuleType("botorch"))
    from confloop.adapters.botorch import BoTorchConformalSelector, botorch_posterior_select

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float64)
            self.detached = False
            self.moved_cpu = False

        def detach(self) -> _FakeTensor:
            out = _FakeTensor(self._arr)
            out.detached = True
            return out

        def cpu(self) -> _FakeTensor:
            out = _FakeTensor(self._arr)
            out.detached = self.detached
            out.moved_cpu = True
            return out

        def numpy(self) -> np.ndarray:
            assert self.detached
            assert self.moved_cpu
            return self._arr

        def clamp_min(self, min_val: float) -> _FakeTensor:
            return _FakeTensor(np.maximum(self._arr, min_val))

        def sqrt(self) -> _FakeTensor:
            return _FakeTensor(np.sqrt(self._arr))

    @dataclass
    class _FakePosterior:
        mean: _FakeTensor
        variance: _FakeTensor

    rng = np.random.default_rng(7)
    n = 24
    raw_mean = rng.normal(-1.0, 0.5, size=n)
    raw_var = np.full(n, 0.04)

    for shape in ((n,), (n, 1), (1, n, 1)):
        bo_sel = BoTorchConformalSelector(q=0.2, cal_fraction=0.5, rng=7)
        sp = bo_sel.split_batch(n)
        post = _FakePosterior(_FakeTensor(raw_mean.reshape(shape)), _FakeTensor(raw_var.reshape(shape)))
        res = bo_sel.select_posterior(
            post,
            sp,
            cal_labels=raw_mean[sp.cal_index] + 0.05 * rng.normal(size=sp.cal_index.size),
            threshold=0.0,
            capacity=4,
        )
        assert res.selected_index.size <= 4

    # Multi-output dim > 1 rejected
    sel = BatchConformalSelector(q=0.2, rng=0)
    sp_bad = sel.split_batch(10)
    bad_post = _FakePosterior(_FakeTensor(np.zeros((10, 2))), _FakeTensor(np.ones((10, 2))))
    with pytest.raises(ValueError, match="single-output"):
        botorch_posterior_select(bad_post, sel, sp_bad, cal_labels=np.zeros(sp_bad.cal_index.size), threshold=0.0)

    bad_post_3d = _FakePosterior(_FakeTensor(np.zeros((2, 10, 1))), _FakeTensor(np.ones((2, 10, 1))))
    with pytest.raises(ValueError, match=r"\(1, n, 1\)"):
        botorch_posterior_select(bad_post_3d, sel, sp_bad, cal_labels=np.zeros(sp_bad.cal_index.size), threshold=0.0)


def test_sklearn_adapter_modes_intervals_and_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    from confloop.adapters.sklearn import ConformalSklearnRegressor

    class _LinearEst:
        def __init__(self, *, support_return_std: bool = False) -> None:
            self.support_return_std = support_return_std
            self.coef = 0.0

        def fit(self, X: np.ndarray, y: np.ndarray) -> _LinearEst:
            self.coef = float(np.mean(y / np.where(X[:, 0] == 0.0, 1.0, X[:, 0])))
            return self

        def predict(self, X: np.ndarray, return_std: bool = False) -> Any:
            preds = self.coef * X[:, 0]
            if return_std:
                assert self.support_return_std
                return preds, np.full(len(X), 0.5)
            return preds

    rng = np.random.default_rng(19)
    X = rng.uniform(1.0, 5.0, size=(200, 2))
    y = 2.0 * X[:, 0] + rng.normal(0.0, 0.3, size=200)

    # 1) Unit-ones fallback with internal split (omits val_* -> emits UserWarning)
    cal_small = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    guard = GuardBandDeferral(tolerance_low=2.5, tolerance_high=9.5)
    reg_plain = ConformalSklearnRegressor(_LinearEst(), calibrator=cal_small, guard_band=guard)
    with pytest.warns(UserWarning, match="val_pred_returns"):
        reg_plain.fit(X, y, cal_fraction=0.5, rng=19)
    lo, hi = reg_plain.predict_interval(X[:15])
    assert lo.shape == (15,)
    assert hi.shape == (15,)
    assert np.all(lo <= hi)
    decs = reg_plain.predict_decision(X[:15])
    assert decs["decisions"].shape == (15,)

    # 2) return_std=True + explicit X_cal, y_cal with disjoint unit IDs and explicit edges/floor
    cal_std = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    reg_std = ConformalSklearnRegressor(
        _LinearEst(support_return_std=True),
        calibrator=cal_std,
        return_std=True,
    )
    reg_std.fit(
        X[:100],
        y[:100],
        X_cal=X[100:],
        y_cal=y[100:],
        unit_ids=range(100),
        cal_unit_ids=range(100, 200),
        bin_edges=np.array([5.5]),
        spread_floor=0.5,
    )
    lo2, hi2 = reg_std.predict_interval(X[:10], unit_ids=range(200, 210))
    assert np.all(hi2 > lo2)
    with pytest.raises(ValueError, match="guard_band"):
        reg_std.predict_decision(X[:10])

    # 3) spread_estimator mode uses held-out residuals (never collapses on memorizing estimators)
    class _MemorizingEst:
        def __init__(self) -> None:
            self._train_x: np.ndarray = np.empty((0, 2))
            self._train_y: np.ndarray = np.empty((0,))

        def fit(self, X_in: np.ndarray, y_in: np.ndarray) -> _MemorizingEst:
            self._train_x = np.asarray(X_in).copy()
            self._train_y = np.asarray(y_in).copy()
            return self

        def predict(self, X_in: np.ndarray) -> np.ndarray:
            out = np.zeros(len(X_in), dtype=np.float64)
            for idx_r, row in enumerate(np.asarray(X_in)):
                matches = np.all(self._train_x == row, axis=1)
                out[idx_r] = float(self._train_y[matches][0]) if np.any(matches) else 2.0 * float(row[0])
            return out

    class _RecordingSpreadEst:
        def __init__(self) -> None:
            self.seen_targets: np.ndarray = np.empty((0,))

        def fit(self, X_in: np.ndarray, y_in: np.ndarray) -> _RecordingSpreadEst:
            self.seen_targets = np.asarray(y_in, dtype=np.float64).copy()
            return self

        def predict(self, X_in: np.ndarray) -> np.ndarray:
            return np.full(len(X_in), max(0.1, float(np.mean(self.seen_targets))))

    cal_sp = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    rec_spread = _RecordingSpreadEst()
    reg_sp = ConformalSklearnRegressor(_MemorizingEst(), calibrator=cal_sp, spread_estimator=rec_spread)
    reg_sp.fit(X[:100], y[:100], X_cal=X[100:], y_cal=y[100:], fit_spread_estimator=True, rng=23)
    assert rec_spread.seen_targets.size > 0
    assert float(np.mean(rec_spread.seen_targets)) > 0.05
    pts = reg_sp.predict(X[:8])
    assert pts.shape == (8,)
    lo3, hi3 = reg_sp.predict_interval(X[:8])
    assert np.all(hi3 > lo3)
    assert reg_sp.get_params()["horizon"] == 1
    reg_sp.set_params(horizon=2)
    assert reg_sp.horizon == 2
    reg_sp.set_params(horizon=1)

    # GuardedLabels blocked
    with pytest.raises(LeakageError):
        reg_sp.predict_interval(GuardedLabels(X[:5]))  # type: ignore[arg-type]

    # 4) Negative spread_estimator predictions are clamped to 0.0 (not rejected as negative)
    class _NegSpreadEst:
        def fit(self, X_in: np.ndarray, y_in: np.ndarray) -> _NegSpreadEst:
            return self

        def predict(self, X_in: np.ndarray) -> np.ndarray:
            return np.full(len(X_in), -0.05, dtype=np.float64)

    reg_neg = ConformalSklearnRegressor(
        _LinearEst(),
        calibrator=MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20),
        spread_estimator=_NegSpreadEst(),
    )
    reg_neg.fit(X[:100], y[:100], X_cal=X[100:], y_cal=y[100:], fit_spread_estimator=True, rng=29)
    lo_neg, hi_neg = reg_neg.predict_interval(X[:8])
    assert np.all(np.isfinite(lo_neg))
    assert np.all(hi_neg > lo_neg)


def test_torch_adapter_ensemble_and_mondrian_device_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTorchTensor:
        def __init__(self, arr: np.ndarray, *, device: str = "cuda:0", dtype: str = "float32") -> None:
            self._arr = np.asarray(arr)
            self.device = device
            self.dtype = dtype
            self._detached = False

        def detach(self) -> _FakeTorchTensor:
            out = _FakeTorchTensor(self._arr, device=self.device, dtype=self.dtype)
            out._detached = True
            return out

        def cpu(self) -> _FakeTorchTensor:
            assert self._detached
            return _FakeTorchTensor(self._arr, device="cpu", dtype=self.dtype)

        def numpy(self) -> np.ndarray:
            assert self.device == "cpu"
            return self._arr

    fake_torch = types.ModuleType("torch")

    def fake_as_tensor(data: Any, *, dtype: Any = None, device: Any = None) -> _FakeTorchTensor:
        return _FakeTorchTensor(
            np.asarray(data),
            device=device if device is not None else "cpu",
            dtype=dtype if dtype is not None else "float64",
        )

    fake_torch.as_tensor = fake_as_tensor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    from confloop.adapters.torch import torch_ensemble_guard, torch_mondrian_intervals

    guard = GuardBandDeferral(-10.0, 10.0)
    # 1D (T,) ensemble preserves ddof=1 spread without 1/sqrt(T) shrinkage
    ens_1d = np.tile(np.array([-1.0, 1.0]), 10)
    d_single = torch_ensemble_guard(guard, _FakeTorchTensor(ens_1d), q_cal=2.0)
    assert not isinstance(d_single, list)
    expected_hw = 2.0 * float(np.std(ens_1d, ddof=1))
    assert (d_single.upper - d_single.lower) == pytest.approx(2.0 * expected_hw)
    assert d_single.decision == "accept"

    # 2D (T, n) batch evaluates each column independently
    ens_2d = np.column_stack([ens_1d, ens_1d + 10.0])
    d_batch = torch_ensemble_guard(guard, _FakeTorchTensor(ens_2d), q_cal=2.0)
    assert isinstance(d_batch, list)
    assert len(d_batch) == 2
    assert d_batch[0].decision == "accept"
    assert d_batch[1].decision == "defer"

    # torch_mondrian_intervals preserves original device & dtype
    rng = np.random.default_rng(31)
    cal = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    preds = rng.normal(size=100)
    spreads = rng.uniform(0.3, 1.0, size=100)
    cal.fit_horizon(
        1,
        preds,
        preds + 0.2 * rng.normal(size=100),
        spreads,
        val_pred_returns=rng.normal(size=60),
        val_raw_spreads=rng.uniform(0.3, 1.0, size=60),
    )

    t_pred = _FakeTorchTensor(preds[:6].astype(np.float32), device="cuda:1", dtype="torch.float32")
    t_spread = _FakeTorchTensor(spreads[:6].astype(np.float32), device="cuda:1", dtype="torch.float32")
    lo_t, hi_t = torch_mondrian_intervals(cal, 1, t_pred, t_spread)
    assert lo_t.device == "cuda:1"
    assert lo_t.dtype == "torch.float32"
    assert hi_t.device == "cuda:1"
    assert hi_t.dtype == "torch.float32"
    lo_np, hi_np = cal.predict_interval(1, preds[:6].astype(np.float32), spreads[:6].astype(np.float32))
    np.testing.assert_allclose(lo_t._arr, lo_np)
    np.testing.assert_allclose(hi_t._arr, hi_np)

    with pytest.raises(LeakageError):
        torch_mondrian_intervals(cal, 1, GuardedLabels(preds[:4]), spreads[:4])


def test_adapters_lazy_getattr_and_star_import() -> None:
    script = """
import sys
import confloop.adapters as adapters

# Accessing submodule lazily via __getattr__ works without importing optional heavy deps
mod = adapters.torch
assert hasattr(mod, "torch_ensemble_guard")
for heavy in ("ribs", "botorch", "gpytorch", "sklearn", "torch", "pandas"):
    assert heavy not in sys.modules, f"{heavy} unexpectedly imported"

try:
    _ = adapters.nonexistent_adapter
except AttributeError:
    pass
else:
    raise AssertionError("Expected AttributeError for unknown attribute")

ns = {}
exec("from confloop.adapters import *", ns)
assert set(adapters.__all__).issubset(ns.keys())
print("LAZY_GETATTR_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=30)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "LAZY_GETATTR_OK" in proc.stdout


def test_sklearn_adapter_group_split_and_spread_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    from confloop.adapters.sklearn import ConformalSklearnRegressor

    class _TrackingEst:
        def __init__(self) -> None:
            self.seen_train_groups: set[int] = set()

        def fit(self, X: np.ndarray, y: np.ndarray) -> _TrackingEst:
            self.seen_train_groups = {int(v) for v in X[:, 1]}
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return X[:, 0]

    # 20 distinct unit groups, each repeated 10 times (200 rows total)
    rng = np.random.default_rng(55)
    group_ids = np.repeat(np.arange(20), 10)
    X = np.column_stack([rng.normal(size=200), group_ids.astype(np.float64)])
    y = X[:, 0] + 0.1 * rng.normal(size=200)

    est = _TrackingEst()
    cal = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    reg = ConformalSklearnRegressor(est, calibrator=cal)
    reg.fit(
        X,
        y,
        unit_ids=[int(g) for g in group_ids],
        allow_duplicate_units=True,
        rng=7,
        bin_edges=np.array([0.0]),
        spread_floor=0.1,
    )

    assert cal.horizons == ()
    cal_units = reg.calibrator_.fitted_unit_ids_[1]
    assert len(cal_units) > 0
    assert est.seen_train_groups.isdisjoint(cal_units)

    # Fewer than 2 distinct unit groups cannot be split without leakage
    with pytest.raises(ValueError, match="distinct unit_ids"):
        ConformalSklearnRegressor(_TrackingEst(), calibrator=MondrianHorizonCalibrator(min_stratum_size=1)).fit(
            X[:10], y[:10], unit_ids=["same"] * 10, allow_duplicate_units=True
        )

    # fit_spread_estimator validation
    with pytest.raises(ValueError, match="spread_estimator"):
        ConformalSklearnRegressor(_TrackingEst()).fit(X[:20], y[:20], fit_spread_estimator=True)
    with pytest.raises(ValueError, match="fit_estimator"):
        ConformalSklearnRegressor(_TrackingEst(), spread_estimator=_TrackingEst()).fit(
            X[:20], y[:20], fit_estimator=False, fit_spread_estimator=True
        )


def test_torch_adapter_bfloat16_and_2d_vectorized_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeBF16Tensor:
        def __init__(self, arr: np.ndarray, *, device: str = "cpu", dtype: str = "torch.bfloat16") -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.device = device
            self.dtype = dtype
            self.float_called = False

        def detach(self) -> _FakeBF16Tensor:
            return self

        def cpu(self) -> _FakeBF16Tensor:
            return self

        def float(self) -> _FakeBF16Tensor:
            out = _FakeBF16Tensor(self._arr, device=self.device, dtype="torch.float32")
            out.float_called = True
            return out

        def numpy(self) -> np.ndarray:
            if "bfloat16" in str(self.dtype):
                raise TypeError("Got unsupported ScalarType BFloat16")
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.as_tensor = lambda data, *, dtype=None, device=None: _FakeBF16Tensor(  # type: ignore[attr-defined]
        np.asarray(data),
        device=device if device is not None else "cpu",
        dtype=dtype if dtype is not None else "torch.float64",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    from confloop.adapters.torch import torch_ensemble_guard, torch_mondrian_intervals

    rng = np.random.default_rng(101)
    ens = rng.normal(loc=5.0, scale=0.6, size=(12, 25)).astype(np.float32)
    guard = GuardBandDeferral(0.0, 10.0, u_ref=0.15, propagate_u_ref=True, min_tur=2.0, w_guard=0.2)

    for q_val in (1.5, float("inf")):
        vec_decs = torch_ensemble_guard(guard, _FakeBF16Tensor(ens), q_cal=q_val)
        assert isinstance(vec_decs, list)
        ref_decs = [guard.decide_from_samples(ens[:, j].astype(np.float64), q_cal=q_val) for j in range(ens.shape[1])]
        assert [d.decision for d in vec_decs] == [d.decision for d in ref_decs]
        np.testing.assert_allclose([d.lower for d in vec_decs], [d.lower for d in ref_decs])
        np.testing.assert_allclose([d.upper for d in vec_decs], [d.upper for d in ref_decs])
        np.testing.assert_allclose([d.tur for d in vec_decs], [d.tur for d in ref_decs])

    # bfloat16 preserved through torch_mondrian_intervals
    cal = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    p = rng.normal(size=100)
    s = rng.uniform(0.3, 1.0, size=100)
    cal.fit_horizon(
        1,
        p,
        p + 0.1 * rng.normal(size=100),
        s,
        val_pred_returns=rng.normal(size=60),
        val_raw_spreads=rng.uniform(0.3, 1.0, size=60),
    )
    lo_t, hi_t = torch_mondrian_intervals(cal, 1, _FakeBF16Tensor(p[:5]), _FakeBF16Tensor(s[:5]))
    assert lo_t.dtype == "torch.bfloat16"
    assert hi_t.dtype == "torch.bfloat16"


def test_ribs_real_dependency_integration() -> None:
    pytest.importorskip("ribs")
    from ribs.archives import GridArchive
    from ribs.emitters import GaussianEmitter
    from ribs.schedulers import Scheduler

    from confloop.adapters.ribs import ConformalRibsSelector

    def score_fn(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.sum(np.square(x), axis=1), np.full(len(x), 0.25)

    def eval_fn(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Negate objective for maximization in pyribs while selection minimizes sum of squares
        return -np.sum(np.square(x), axis=1), x[:, :2]

    # 1) Multi-round Scheduler loop using tell_mode="full_tell"
    archive_full = GridArchive(solution_dim=2, dims=[10, 10], ranges=[(-4.0, 4.0), (-4.0, 4.0)])
    emitter_full = GaussianEmitter(archive_full, sigma=0.5, x0=np.zeros(2), batch_size=20, seed=0)
    sched_full = Scheduler(archive_full, [emitter_full])
    sel_full = ConformalRibsSelector(q=0.25, cal_fraction=0.5, rng=12)

    max_inserted = 0
    for rnd in range(2):
        selected, res = sel_full.ask_select(
            sched_full,
            score_fn,
            eval_fn,
            threshold=2.0,
            capacity=4,
            unit_ids=[f"full_{rnd}_{i}" for i in range(20)],
            tell_selected=True,
            tell_mode="full_tell",
        )
        assert selected.shape[0] == res.selected_index.size
        max_inserted += 10 + res.selected_index.size
    assert 0 < len(archive_full) <= max_inserted

    # 2) Single-round Scheduler using tell_mode="archive"
    archive_sub = GridArchive(solution_dim=2, dims=[10, 10], ranges=[(-4.0, 4.0), (-4.0, 4.0)])
    emitter_sub = GaussianEmitter(archive_sub, sigma=0.5, x0=np.zeros(2), batch_size=20, seed=1)
    sched_sub = Scheduler(archive_sub, [emitter_sub])
    sel_sub = ConformalRibsSelector(q=0.25, cal_fraction=0.5, rng=13)
    selected_sub, res_sub = sel_sub.ask_select(
        sched_sub,
        score_fn,
        eval_fn,
        threshold=2.0,
        capacity=4,
        tell_selected=True,
        tell_mode="archive",
    )
    assert selected_sub.shape[0] == res_sub.selected_index.size
    assert 0 < len(archive_sub) <= 10 + res_sub.selected_index.size


def test_sklearn_real_dependency_integration() -> None:
    sklearn_base = pytest.importorskip("sklearn.base")
    sklearn_ensemble = pytest.importorskip("sklearn.ensemble")
    sklearn_linear = pytest.importorskip("sklearn.linear_model")

    from confloop.adapters.sklearn import ConformalSklearnRegressor

    rng = np.random.default_rng(77)
    X = rng.normal(size=(260, 4))
    noise = 0.25 + 0.5 * np.abs(X[:, 0])
    y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0.0, noise)

    rf_mean = sklearn_ensemble.RandomForestRegressor(n_estimators=15, random_state=0)
    rf_spread = sklearn_ensemble.RandomForestRegressor(n_estimators=15, random_state=1)
    cal = MondrianHorizonCalibrator(n_strata=2, alpha=0.10, delta=None, min_stratum_size=20)
    reg = ConformalSklearnRegressor(rf_mean, calibrator=cal, spread_estimator=rf_spread)

    reg.fit(X[:200], y[:200], fit_spread_estimator=True, cal_fraction=0.5, spread_fraction=0.3, rng=77)
    preds = reg.predict(X[200:])
    lo, hi = reg.predict_interval(X[200:])
    assert preds.shape == (60,)
    assert np.all(hi > lo)
    assert float(np.median(hi - lo)) > 0.1
    assert cal.horizons == ()

    # get_params / set_params and sklearn.base.clone isolation
    params = reg.get_params(deep=True)
    assert params["estimator__n_estimators"] == 15
    reg.set_params(estimator__n_estimators=12)
    assert reg.estimator.n_estimators == 12

    cloned = sklearn_base.clone(reg)
    assert not cloned.is_fitted_
    assert cloned.calibrator.horizons == ()
    with pytest.raises(RuntimeError, match="fitted"):
        cloned.predict(X[200:])
    with pytest.raises(RuntimeError, match="fitted"):
        cloned.predict_interval(X[200:])

    # Ridge spread_estimator can predict negative values on extrapolation -> clamped safely to 0.0
    X_lin = rng.uniform(0.0, 2.0, size=(200, 1))
    y_lin = 2.0 * X_lin[:, 0] + 0.05 * (2.0 - X_lin[:, 0]) * rng.normal(size=200)
    reg_ridge = ConformalSklearnRegressor(
        sklearn_linear.Ridge(alpha=1.0),
        calibrator=MondrianHorizonCalibrator(n_strata=2, alpha=0.10, delta=None, min_stratum_size=20),
        spread_estimator=sklearn_linear.Ridge(alpha=0.1),
    )
    reg_ridge.fit(X_lin, y_lin, fit_spread_estimator=True, cal_fraction=0.5, spread_fraction=0.3, rng=5)
    X_extrap = np.array([[50.0], [-50.0], [100.0]])
    lo_ex, hi_ex = reg_ridge.predict_interval(X_extrap)
    assert np.all(np.isfinite(lo_ex))
    assert np.all(np.isfinite(hi_ex))
    assert np.all(lo_ex <= hi_ex)


def test_botorch_real_dependency_integration() -> None:
    pytest.importorskip("botorch")
    torch = pytest.importorskip("torch")
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from gpytorch.mlls import ExactMarginalLogLikelihood

    from confloop.adapters.botorch import BoTorchConformalSelector

    torch.manual_seed(0)
    train_x = torch.linspace(0.0, 1.0, 12, dtype=torch.float64).unsqueeze(-1)
    train_y = torch.sin(2.0 * torch.pi * train_x) + 0.05 * torch.randn_like(train_x)
    model = SingleTaskGP(train_x, train_y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)

    pool_x = torch.linspace(0.0, 1.0, 24, dtype=torch.float64).unsqueeze(-1)
    with torch.no_grad():
        posterior = model.posterior(pool_x)
        cal_y = torch.sin(2.0 * torch.pi * pool_x).squeeze(-1).numpy()

    sel = BoTorchConformalSelector(q=0.2, cal_fraction=0.5, rng=42)
    sp = sel.split_batch(24)
    res = sel.select_posterior(posterior, sp, cal_labels=cal_y[sp.cal_index], threshold=0.0, capacity=4)
    assert res.selected_index.size <= 4
    assert set(res.selected_index.tolist()).issubset(set(sp.test_index.tolist()))


def test_torch_real_dependency_integration() -> None:
    torch = pytest.importorskip("torch")
    from confloop.adapters.torch import torch_ensemble_guard, torch_mondrian_intervals

    guard = GuardBandDeferral(-5.0, 5.0, u_ref=0.1, propagate_u_ref=True, min_tur=2.0)
    ens_f32 = torch.tensor([[-0.5, 4.5], [0.5, 5.5], [-0.2, 4.8], [0.2, 5.2]], dtype=torch.float32)
    decs_f32 = torch_ensemble_guard(guard, ens_f32, q_cal=1.5)
    assert isinstance(decs_f32, list)
    assert len(decs_f32) == 2
    assert decs_f32[0].decision == "accept"
    assert decs_f32[1].decision == "defer"

    ens_bf16 = ens_f32.to(dtype=torch.bfloat16)
    decs_bf16 = torch_ensemble_guard(guard, ens_bf16, q_cal=1.5)
    assert isinstance(decs_bf16, list)
    assert [d.decision for d in decs_bf16] == ["accept", "defer"]

    rng = np.random.default_rng(88)
    cal = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    p = rng.normal(size=100)
    s = rng.uniform(0.3, 1.0, size=100)
    cal.fit_horizon(
        1,
        p,
        p + 0.1 * rng.normal(size=100),
        s,
        val_pred_returns=rng.normal(size=60),
        val_raw_spreads=rng.uniform(0.3, 1.0, size=60),
    )

    for dt in (torch.float32, torch.bfloat16):
        tp = torch.tensor(p[:5], dtype=dt)
        ts = torch.tensor(s[:5], dtype=dt)
        lo_t, hi_t = torch_mondrian_intervals(cal, 1, tp, ts)
        assert lo_t.dtype == dt
        assert hi_t.dtype == dt
        assert lo_t.device == tp.device
        assert hi_t.device == tp.device
        assert torch.all(lo_t <= hi_t)
