"""Anti-leakage and RNG stream isolation tests for confloop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from confloop import (
    BatchConformalSelector,
    CalSelectPlus,
    ConformalCascadeGate,
    DelayBlockTracker,
    GuardBandDeferral,
    MondrianHorizonCalibrator,
    bh_select,
    pac_beta_binomial_quantile,
    uniform_thin,
    weighted_conformal_quantile,
)
from confloop.cascade import BettingCUSUM
from confloop.contracts import GuardedLabels, IsolatedRNGStreams, LeakageError
from confloop.metrics import (
    aurc,
    beta_binomial_coverage_check,
    fdp_fcr,
    holm_bonferroni,
    moving_block_bootstrap_ci,
    winkler_score,
)
from confloop.selection import lexicographic_pvalues
from confloop.tracking import MatchedClockControls


def test_isolated_rng_streams_bit_for_bit_invariance() -> None:
    s1 = IsolatedRNGStreams.from_seed(123456)
    s2 = IsolatedRNGStreams.from_seed(123456)

    # Heavy diagnostic usage on s1 only
    diag_series = np.linspace(0.0, 1.0, 100)
    _ = moving_block_bootstrap_ci(diag_series, block_len=10, n_boot=500, rng=s1.diagnostics)
    _ = s1.diagnostics.normal(size=1000)

    # Optimizer and calibrator streams must remain bit-for-bit identical
    opt_1 = s1.optimizer.standard_normal(size=50)
    opt_2 = s2.optimizer.standard_normal(size=50)
    np.testing.assert_array_equal(opt_1, opt_2)

    sel_1 = BatchConformalSelector(q=0.2, cal_fraction=0.5, rng=s1.calibrator)
    sel_2 = BatchConformalSelector(q=0.2, cal_fraction=0.5, rng=s2.calibrator)
    sp_1 = sel_1.split_batch(30)
    sp_2 = sel_2.split_batch(30)
    np.testing.assert_array_equal(sp_1.cal_index, sp_2.cal_index)
    np.testing.assert_array_equal(sp_1.tie_keys, sp_2.tie_keys)

    y = np.linspace(-1.0, 1.0, 30)
    mu = y + 0.05
    sc = np.ones(30)
    r1 = sel_1.select_after_cal(sp_1, cal_labels=y[sp_1.cal_index], pred_means=mu, pred_scales=sc, threshold=0.0, capacity=4)
    r2 = sel_2.select_after_cal(sp_2, cal_labels=y[sp_2.cal_index], pred_means=mu, pred_scales=sc, threshold=0.0, capacity=4)
    np.testing.assert_array_equal(r1.selected_index, r2.selected_index)


def test_guarded_labels_blocks_numpy_and_all_operators() -> None:
    raw = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    guarded = GuardedLabels(raw, tag="heldout_test")

    # Direct array/protocol accesses raise LeakageError (subclass of RuntimeError)
    assert issubclass(LeakageError, RuntimeError)
    with pytest.raises(LeakageError):
        np.asarray(guarded)
    with pytest.raises(LeakageError):
        _ = guarded[0]
    with pytest.raises(LeakageError):
        _ = len(guarded)
    with pytest.raises(LeakageError):
        iter(guarded)
    with pytest.raises(LeakageError):
        bool(guarded)
    with pytest.raises(LeakageError):
        guarded.tolist()
    with pytest.raises(LeakageError):
        float(GuardedLabels(np.array([1.0])))
    with pytest.raises(LeakageError):
        GuardedLabels(guarded)

    # Selection operators
    with pytest.raises(LeakageError):
        lexicographic_pvalues(guarded, raw)
    with pytest.raises(LeakageError):
        bh_select(guarded, q=0.2)
    with pytest.raises(LeakageError):
        uniform_thin(guarded, capacity=2)
    sel = BatchConformalSelector(q=0.2, rng=1)
    sp = sel.split_batch(10)
    with pytest.raises(LeakageError):
        sel.select_after_cal(sp, cal_labels=guarded, pred_means=np.zeros(10), pred_scales=np.ones(10), threshold=0.0)

    # Mondrian operators
    with pytest.raises(LeakageError):
        pac_beta_binomial_quantile(guarded, alpha=0.1, delta=0.1)
    mon = MondrianHorizonCalibrator(min_stratum_size=2)
    with pytest.raises(LeakageError):
        mon.fit_uncertainty_scales(guarded, raw)
    with pytest.raises(LeakageError):
        mon.fit_horizon(1, raw, guarded, raw)

    # Tracking operators
    with pytest.raises(LeakageError):
        weighted_conformal_quantile(guarded, np.ones(5), alpha=0.1)
    trk = DelayBlockTracker()
    with pytest.raises(LeakageError):
        trk.fit_scale(guarded, np.arange(5))
    with pytest.raises(LeakageError):
        CalSelectPlus().fit(guarded, np.arange(5))
    with pytest.raises(LeakageError):
        MatchedClockControls().fit(guarded, np.arange(5))

    # Cascade operators
    with pytest.raises(LeakageError):
        BettingCUSUM().update(guarded)  # type: ignore[arg-type]
    with pytest.raises(LeakageError):
        GuardBandDeferral(0.0, 1.0).decide_from_samples(guarded, q_cal=1.0)
    with pytest.raises(LeakageError):
        ConformalCascadeGate(cusum=BettingCUSUM()).route(p_value=guarded)  # type: ignore[arg-type]


def test_metrics_evaluate_guarded_labels_cleanly() -> None:
    rng = np.random.default_rng(11)
    n = 60
    y_raw = rng.normal(size=n)
    lo_raw = y_raw - 1.5
    hi_raw = y_raw + 1.5
    cov_raw = (y_raw >= lo_raw) & (y_raw <= hi_raw)
    good_raw = y_raw > 0.0
    pvals_raw = rng.uniform(0.0, 1.0, size=10)

    y_g = GuardedLabels(y_raw)
    cov_g = GuardedLabels(cov_raw)
    good_g = GuardedLabels(good_raw)
    pvals_g = GuardedLabels(pvals_raw)

    assert beta_binomial_coverage_check(cov_g, n_cal=50, alpha=0.10) == beta_binomial_coverage_check(
        cov_raw, n_cal=50, alpha=0.10
    )
    np.testing.assert_allclose(
        winkler_score(y_g, lo_raw, hi_raw, alpha=0.10),
        winkler_score(y_raw, lo_raw, hi_raw, alpha=0.10),
    )
    assert fdp_fcr(np.array([0, 1, 2]), good_g, lo_raw, hi_raw, y_g) == fdp_fcr(
        np.array([0, 1, 2]), good_raw, lo_raw, hi_raw, y_raw
    )
    assert aurc(GuardedLabels(np.abs(y_raw)), np.linspace(0.0, 1.0, n)) == pytest.approx(
        aurc(np.abs(y_raw), np.linspace(0.0, 1.0, n))
    )
    assert moving_block_bootstrap_ci(y_g, block_len=5, n_boot=100, rng=7) == moving_block_bootstrap_ci(
        y_raw, block_len=5, n_boot=100, rng=7
    )
    np.testing.assert_allclose(holm_bonferroni(pvals_g), holm_bonferroni(pvals_raw))


@dataclass(frozen=True, slots=True)
class _PayloadHolder:
    items: object


def test_guarded_labels_blocked_inside_nested_structures() -> None:
    guarded = GuardedLabels(np.array([0.1, 0.2, 0.3]), tag="nested_oracle")
    obj_arr = np.empty(2, dtype=object)
    obj_arr[0] = 1.0
    obj_arr[1] = guarded
    cyclic_box: list[object] = [_PayloadHolder(items=guarded)]
    cyclic_box.append(cyclic_box)

    with pytest.raises(LeakageError):
        lexicographic_pvalues(obj_arr, np.array([0.1]))  # type: ignore[arg-type]
    with pytest.raises(LeakageError):
        MondrianHorizonCalibrator(min_stratum_size=2).fit_horizon(1, np.zeros(2), obj_arr, np.ones(2))  # type: ignore[arg-type]
    with pytest.raises(LeakageError):
        DelayBlockTracker().fit_scale(cyclic_box, np.arange(2))  # type: ignore[arg-type]
    with pytest.raises(LeakageError):
        BettingCUSUM().update(_PayloadHolder(items=guarded))  # type: ignore[arg-type]

