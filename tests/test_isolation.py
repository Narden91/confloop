"""Clean-subprocess import isolation tests for confloop."""

from __future__ import annotations

import subprocess
import sys

_ISOLATION_SCRIPT = """
import importlib.abc
import sys

BLOCKED = frozenset({"torch", "sklearn", "ribs", "botorch", "mujoco"})
FORBIDDEN_AFTER = BLOCKED | frozenset({"pandas", "matplotlib"})

class BlockHeavyDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked optional heavy dependency: {fullname}")
        return None

sys.meta_path.insert(0, BlockHeavyDeps())

import numpy as np
import confloop
import confloop.contracts
import confloop.adapters
import confloop.adapters.botorch
import confloop.adapters.ribs
import confloop.adapters.sklearn
import confloop.adapters.torch
from confloop import (
    BatchConformalSelector,
    CalSelectPlus,
    ConformalCascadeGate,
    DelayBlockTracker,
    GuardBandDeferral,
    GuardedLabels,
    IsolatedRNGStreams,
    LeakageError,
    MondrianHorizonCalibrator,
    bh_fcr_intervals,
    bh_select,
    pac_beta_binomial_quantile,
    uniform_thin,
    weighted_conformal_quantile,
    weighted_lexicographic_pvalues,
)
from confloop.cascade import BettingCUSUM, welch_satterthwaite_df
from confloop.metrics import (
    aurc,
    beta_binomial_coverage_check,
    fdp_fcr,
    holm_bonferroni,
    moving_block_bootstrap_ci,
    pinball_loss,
    winkler_score,
    worst_group_coverage,
)

for mod in FORBIDDEN_AFTER:
    assert mod not in sys.modules, f"{mod} unexpectedly loaded"

streams = IsolatedRNGStreams.from_seed(0)
rng = streams.calibrator

# 1. Selection
sel = BatchConformalSelector(q=0.2, rng=rng)
sp = sel.split_batch(20)
sres = sel.select_after_cal(
    sp,
    cal_labels=rng.normal(size=sp.cal_index.size),
    pred_means=rng.normal(size=20),
    pred_scales=np.ones(20),
    threshold=0.0,
    capacity=3,
)
_ = bh_select(np.array([0.01, 0.2, 0.8]), 0.1)
_ = uniform_thin(sres.discovery_index, 2, rng=rng)
_ = weighted_lexicographic_pvalues(
    np.array([0.1, 0.4, 0.9]),
    np.array([0.2, 0.8]),
    np.array([1.0, 2.0, 1.0]),
    np.array([1.0, 1.5]),
    rng=rng,
)
_ = bh_fcr_intervals(
    np.abs(rng.normal(size=30)),
    rng.normal(size=20),
    np.ones(20),
    sres.selected_index,
    n_test=int(sp.test_index.size),
    q=0.2,
)

# 2. Mondrian
_ = pac_beta_binomial_quantile(rng.exponential(size=200), 0.1, 0.1)
mon = MondrianHorizonCalibrator(n_strata=3, alpha=0.1, delta=0.1, min_stratum_size=20)
pred = rng.normal(size=120)
spr = rng.uniform(0.3, 1.0, size=120)
val_pred = rng.normal(size=60)
val_spr = rng.uniform(0.3, 1.0, size=60)
mon.fit_horizon(
    1,
    pred,
    pred + 0.1 * rng.normal(size=120),
    spr,
    unit_ids=range(120),
    val_pred_returns=val_pred,
    val_raw_spreads=val_spr,
    val_unit_ids=range(120, 180),
    signed_residuals=True,
)
_ = mon.predict_interval(1, pred[:5], spr[:5], unit_ids=range(180, 185))
_ = MondrianHorizonCalibrator.from_dict(mon.to_dict())

# 3. Tracking
res = np.abs(rng.normal(size=240))
ph = np.arange(240) % 24
ts = np.arange(240, dtype=float)
trk = DelayBlockTracker(alpha=0.1, period=24)
trk.fit_scale(res[:120], ph[:120], fit_timestamps=ts[:120])
trk.calibrate(res[120:180], ph[120:180], cal_timestamps=ts[120:180])
_ = trk.track(res[180:], ph[180:], ts[180:], horizon=4)
_ = CalSelectPlus(alpha=0.1, period=24).fit(res[:180], ph[:180], n_folds=2).half_widths(ph[180:])
_ = weighted_conformal_quantile(res[:20], np.ones(20), 0.1)

# 4. Cascade
cusum = BettingCUSUM(alpha=0.05, kappa=(0.3, 0.7), mode="page_cusum")
guard = GuardBandDeferral(-1.0, 1.0, w_guard=0.05)
gate = ConformalCascadeGate(cusum=cusum, guard_band=guard)
_ = gate.route(p_value=0.4, residual=0.2, threshold=1.0, interval=(-0.5, 0.5))
_ = guard.decide_batch(np.array([-0.5, 0.5]), np.array([0.5, 1.5]))
_ = welch_satterthwaite_df(np.array([0.3, 0.4]), np.array([5.0, 10.0]))

# 5. Metrics & Contracts
guarded_y = GuardedLabels(np.zeros(5), tag="iso")
_ = beta_binomial_coverage_check(np.ones(20, dtype=bool), 30, 0.1)
_ = winkler_score(guarded_y, -np.ones(5), np.ones(5), 0.1)
_ = pinball_loss(guarded_y, np.zeros(5), 0.5)
_ = fdp_fcr(np.array([0, 1]), np.array([True, False, True]))
_ = worst_group_coverage(np.array([True, False, True, True]), np.array(["a", "a", "b", "b"]))
_ = aurc(np.array([0.0, 1.0, 0.5]), np.array([0.1, 0.9, 0.4]))
_ = moving_block_bootstrap_ci(rng.normal(size=40), block_len=5, n_boot=50, rng=rng, circular=True)
_ = holm_bonferroni(np.array([0.01, 0.04, 0.5]))
assert issubclass(LeakageError, RuntimeError)

for mod in FORBIDDEN_AFTER:
    assert mod not in sys.modules, f"{mod} loaded after executing core operators"

print("ISOLATION_OK", confloop.__version__)
"""


def test_clean_subprocess_blocks_heavy_dependencies() -> None:
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", _ISOLATION_SCRIPT],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "ISOLATION_OK 0.5.1" in proc.stdout
