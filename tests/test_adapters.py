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

    class _SpreadEst:
        def fit(self, X: np.ndarray, y: np.ndarray) -> _SpreadEst:
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(len(X), 0.4)

    rng = np.random.default_rng(19)
    X = rng.uniform(1.0, 5.0, size=(200, 2))
    y = 2.0 * X[:, 0] + rng.normal(0.0, 0.3, size=200)

    # 1) Unit-ones fallback with internal split
    cal_small = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    guard = GuardBandDeferral(tolerance_low=2.5, tolerance_high=9.5)
    reg_plain = ConformalSklearnRegressor(_LinearEst(), calibrator=cal_small, guard_band=guard)
    reg_plain.fit(X, y, cal_fraction=0.5, rng=19)
    lo, hi = reg_plain.predict_interval(X[:15])
    assert lo.shape == (15,)
    assert hi.shape == (15,)
    assert np.all(lo <= hi)
    decs = reg_plain.predict_decision(X[:15])
    assert decs["decisions"].shape == (15,)

    # 2) return_std=True + explicit X_cal, y_cal with disjoint unit IDs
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
    )
    lo2, hi2 = reg_std.predict_interval(X[:10], unit_ids=range(200, 210))
    assert np.all(hi2 > lo2)
    with pytest.raises(ValueError, match="guard_band"):
        reg_std.predict_decision(X[:10])

    # 3) spread_estimator mode
    cal_sp = MondrianHorizonCalibrator(n_strata=2, alpha=0.1, delta=None, min_stratum_size=20)
    reg_sp = ConformalSklearnRegressor(_LinearEst(), calibrator=cal_sp, spread_estimator=_SpreadEst())
    reg_sp.fit(X[:100], y[:100], X_cal=X[100:], y_cal=y[100:], fit_spread_estimator=True)
    lo3, hi3 = reg_sp.predict_interval(X[:8])
    assert np.all(hi3 > lo3)

    # GuardedLabels blocked
    with pytest.raises(LeakageError):
        reg_sp.predict_interval(GuardedLabels(X[:5]))  # type: ignore[arg-type]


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
    cal.fit_horizon(1, preds, preds + 0.2 * rng.normal(size=100), spreads)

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
    reg.fit(X, y, unit_ids=[int(g) for g in group_ids], allow_duplicate_units=True, rng=7)

    cal_units = cal.fitted_unit_ids_[1]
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
    cal.fit_horizon(1, p, p + 0.1 * rng.normal(size=100), s)
    lo_t, hi_t = torch_mondrian_intervals(cal, 1, _FakeBF16Tensor(p[:5]), _FakeBF16Tensor(s[:5]))
    assert lo_t.dtype == "torch.bfloat16"
    assert hi_t.dtype == "torch.bfloat16"
