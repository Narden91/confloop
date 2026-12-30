"""Adversarial numerical precision, edge-case, and mutation-invariant tests for confloop."""

from __future__ import annotations

import math

import numpy as np
import pytest

from confloop import (
    BatchConformalSelector,
    CalSelectPlus,
    DelayBlockTracker,
    GuardBandDeferral,
    MondrianHorizonCalibrator,
    bh_fcr_intervals,
    bh_select,
    pac_beta_binomial_quantile,
    weighted_conformal_quantile,
    weighted_lexicographic_pvalues,
)
from confloop.cascade import BettingCUSUM, welch_satterthwaite_df
from confloop.contracts import check_chronological_timestamps
from confloop.metrics import (
    aurc,
    moving_block_bootstrap_ci,
    pinball_loss,
    winkler_score,
)
from confloop.selection import lexicographic_pvalues
from confloop.tracking import MatchedClockControls


@pytest.mark.parametrize(
    ("unit", "delta_ns"),
    [
        ("ns", 1),
        ("us", 1_000),
        ("ms", 1_000_000),
        ("h", 3_600_000_000_000),
    ],
)
def test_datetime64_2026_spacings_and_tracker_precision(unit: str, delta_ns: int) -> None:
    """2026+ datetime64[ns] timestamps at 1 ns, 1 us, 1 ms, and 1 h never collide in int64."""
    base = np.datetime64("2026-08-19T14:22:33.000000000", "ns")
    n_fit, n_cal, n_test = 60, 40, 40
    n_total = n_fit + n_cal + n_test
    offsets = np.arange(n_total, dtype=np.int64) * np.int64(delta_ns)
    ts = base + offsets.astype("timedelta64[ns]")

    rel = check_chronological_timestamps(ts, strictly_increasing=True)
    np.testing.assert_allclose(rel, offsets.astype(np.float64), rtol=0.0, atol=0.0)

    rng = np.random.default_rng(2026 + len(unit))
    res = np.abs(rng.normal(size=n_total))
    phases = np.arange(n_total, dtype=np.int64) % 24

    tracker = DelayBlockTracker(alpha=0.10, period=24, granularity="phase", eta_blk=0.30)
    tracker.fit_scale(res[:n_fit], phases[:n_fit], fit_timestamps=ts[:n_fit])
    tracker.calibrate(res[n_fit : n_fit + n_cal], phases[n_fit : n_fit + n_cal], cal_timestamps=ts[n_fit : n_fit + n_cal])

    horizon_td = np.timedelta64(3 * delta_ns, "ns")
    q_out, info = tracker.track(
        res[n_fit + n_cal :],
        phases[n_fit + n_cal :],
        ts[n_fit + n_cal :],
        horizon=horizon_td,
    )
    assert q_out.shape == (n_test,)
    assert np.all(np.isfinite(q_out))
    assert info["delay_count"] == 3


@pytest.mark.parametrize("mag", [1e-12, 1e-6, 1.0, 1e6, 1e12])
def test_extreme_magnitudes_no_nan_and_scale_covariance(mag: float) -> None:
    """Operators stay finite (no NaN or overflow) and preserve scale covariance across 24 orders of magnitude."""
    rng = np.random.default_rng(42)
    cal = np.abs(rng.normal(size=120)) * mag
    test = np.abs(rng.normal(size=20)) * mag
    weights = rng.uniform(0.5, 2.0, size=120)

    q_w = float(weighted_conformal_quantile(cal, weights, alpha=0.10))
    assert math.isfinite(q_w)
    if mag == 1.0:
        assert q_w > 0.0
    else:
        q_unit = float(weighted_conformal_quantile(cal / mag, weights, alpha=0.10))
        assert q_w == pytest.approx(mag * q_unit, rel=1e-11, abs=1e-24)

    q_pac = pac_beta_binomial_quantile(cal, alpha=0.10, delta=0.10)
    assert math.isfinite(q_pac)
    q_pac_unit = pac_beta_binomial_quantile(cal / mag, alpha=0.10, delta=0.10)
    assert q_pac == pytest.approx(mag * q_pac_unit, rel=1e-11, abs=1e-24)

    pvals = lexicographic_pvalues(cal, test, rng=7)
    wpvals = weighted_lexicographic_pvalues(cal, test, weights, np.ones(20), rng=7)
    assert np.all(np.isfinite(pvals))
    assert np.all((pvals > 0.0) & (pvals <= 1.0))
    assert np.all(np.isfinite(wpvals))
    assert np.all((wpvals > 0.0) & (wpvals <= 1.0))

    lo_fcr, hi_fcr = bh_fcr_intervals(
        cal,
        np.full(10, 2.0 * mag),
        np.full(10, mag),
        np.array([0, 3, 7]),
        n_test=10,
        q=0.2,
    )
    assert np.all(np.isfinite(lo_fcr))
    assert np.all(np.isfinite(hi_fcr))
    assert np.all(lo_fcr <= hi_fcr)

    y_true = np.zeros(5)
    lo_int = np.full(5, -mag)
    hi_int = np.full(5, mag)
    ws = winkler_score(y_true, lo_int, hi_int, alpha=0.10)
    pb = pinball_loss(y_true + mag, lo_int, tau=0.25)
    assert np.all(np.isfinite(ws))
    assert np.allclose(ws, 2.0 * mag)
    assert np.all(np.isfinite(pb))

    guard = GuardBandDeferral(-10.0 * mag, 10.0 * mag, u_ref=0.1 * mag, propagate_u_ref=True)
    dec = guard.decide(-2.0 * mag, 2.0 * mag, u_ai=0.5 * mag)
    assert dec.decision == "accept"
    assert math.isfinite(dec.tur)
    assert dec.tur == pytest.approx(5.0)

    # DelayBlockTracker on extreme magnitudes stays finite and non-negative
    n_fit, n_cal, n_test = 60, 40, 40
    res_all = np.abs(rng.normal(size=n_fit + n_cal + n_test)) * mag
    ph_all = np.arange(n_fit + n_cal + n_test) % 12
    ts_all = np.arange(n_fit + n_cal + n_test, dtype=np.float64)
    trk = DelayBlockTracker(alpha=0.10, period=12, granularity="phase", scale_floor=1e-15)
    trk.fit_scale(res_all[:n_fit], ph_all[:n_fit], fit_timestamps=ts_all[:n_fit])
    trk.calibrate(res_all[n_fit : n_fit + n_cal], ph_all[n_fit : n_fit + n_cal], cal_timestamps=ts_all[n_fit : n_fit + n_cal])
    hw, _ = trk.track(res_all[n_fit + n_cal :], ph_all[n_fit + n_cal :], ts_all[n_fit + n_cal :], horizon=2)
    assert np.all(np.isfinite(hw))
    assert np.all(hw >= 0.0)


def test_degenerate_all_zero_residuals_and_full_ties() -> None:
    """All-zero residuals and 100% tied scores never cause division by zero or NaN."""
    n = 160
    zeros = np.zeros(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    phases = np.arange(n, dtype=np.int64) % 12

    # Mondrian with all-zero predictions and all-zero targets/spreads (multi-stratum fallback warns)
    mon = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    with pytest.warns(UserWarning, match="val_pred_returns"):
        tbl = mon.fit_horizon(1, zeros, zeros, zeros)
    assert tbl.spread_floor >= 1e-6
    assert np.all(np.isfinite(tbl.scales))
    lo, hi = mon.predict_interval(1, zeros[:10], zeros[:10])
    np.testing.assert_array_equal(lo, np.zeros(10))
    np.testing.assert_array_equal(hi, np.zeros(10))

    # DelayBlockTracker, CalSelectPlus, MatchedClockControls on all-zero residuals
    trk = DelayBlockTracker(alpha=0.10, period=12, granularity="auto")
    trk.fit_scale(zeros[:80], phases[:80])
    trk.calibrate(zeros[80:120], phases[80:120])
    hw, _ = trk.track(zeros[120:], phases[120:], np.arange(40, dtype=np.float64), horizon=2)
    assert np.all(np.isfinite(hw))
    assert np.all(hw >= 0.0)

    csp = CalSelectPlus(alpha=0.10, period=12).fit(zeros[:120], phases[:120], n_folds=2)
    assert np.all(csp.half_widths(phases[120:]) == 0.0)

    ctrls = MatchedClockControls.fit_all(zeros[:120], phases[:120], alpha=0.10, period=12)
    for c in ctrls.values():
        assert np.all(c.half_widths(phases[120:]) == 0.0)

    # 100% tied scores across selection & AURC
    p_tied = lexicographic_pvalues(ones[:50], ones[:20], rng=11)
    assert p_tied.shape == (20,)
    assert np.all(np.isfinite(p_tied))
    assert np.all((p_tied > 0.0) & (p_tied <= 1.0))

    wp_tied = weighted_lexicographic_pvalues(ones[:50], ones[:20], ones[:50], ones[:20], rng=11)
    np.testing.assert_allclose(wp_tied, p_tied)

    # BH selection when all p-values are identical at q boundary
    assert bh_select(np.full(10, 0.10), q=0.10).size == 10
    assert bh_select(np.full(10, 0.100001), q=0.10).size == 0

    # AURC on constant scores equals mean risk
    risks = np.linspace(0.0, 1.0, 25)
    assert aurc(risks, np.full(25, 3.14)) == pytest.approx(float(np.mean(risks)))


def test_infinite_quantile_downstream_propagation() -> None:
    """+inf quantiles from small sample counts propagate cleanly without NaN."""
    small_scores = np.array([0.2, 0.5, 1.0, 1.4])
    q_inf = pac_beta_binomial_quantile(small_scores, alpha=0.05, delta=0.01)
    assert math.isinf(q_inf)
    assert q_inf > 0.0

    # Mondrian predict_interval with +inf stratum quantile
    cal = MondrianHorizonCalibrator(n_strata=1, alpha=0.05, delta=0.01, min_stratum_size=4)
    tbl = cal.fit_horizon(
        1,
        np.zeros(4),
        small_scores,
        np.ones(4),
        val_pred_returns=np.zeros(4),
        val_raw_spreads=np.ones(4),
    )
    assert math.isinf(tbl.scales[0])
    lo, hi = cal.predict_interval(1, np.array([1.0, -2.0]), np.array([0.5, 1.0]))
    assert np.all(lo == -math.inf)
    assert np.all(hi == math.inf)

    # GuardBandDeferral scalar & batch with (-inf, +inf)
    guard = GuardBandDeferral(-5.0, 5.0, u_ref=0.2, propagate_u_ref=True, min_tur=1.5)
    d = guard.decide(float(lo[0]), float(hi[0]), u_ai=1.0)
    assert d.decision == "defer"
    assert d.lower == -math.inf
    assert d.upper == math.inf
    assert d.straddles_low
    assert d.straddles_high

    db = guard.decide_batch(lo, hi, u_ai=1.0)
    assert db["decisions"].tolist() == ["defer", "defer"]
    assert np.all(db["lower"] == -math.inf)
    assert np.all(db["upper"] == math.inf)

    # Winkler score on (-inf, +inf) produces +inf (never NaN)
    ws = winkler_score(np.array([0.0, 10.0]), lo, hi, alpha=0.05)
    assert np.all(np.isinf(ws))
    assert not np.any(np.isnan(ws))

    # bh_fcr_intervals when calibration size is too small returns (-inf, +inf)
    lo_fcr, hi_fcr = bh_fcr_intervals(
        np.array([0.1, 0.2]),
        np.array([1.0, 2.0]),
        np.array([1.0, 1.0]),
        np.array([0]),
        n_test=10,
        q=0.10,
    )
    assert np.all(lo_fcr == -math.inf)
    assert np.all(hi_fcr == math.inf)


def test_boolean_argument_rejection_across_operators() -> None:
    """Booleans passed to numeric/integer arguments must raise ValueError, not silently cast to 0/1."""
    sel = BatchConformalSelector(q=0.2, rng=0)
    sp = sel.split_batch(10)
    with pytest.raises(ValueError, match="not bool"):
        BatchConformalSelector(q=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_pool"):
        sel.split_batch(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capacity"):
        sel.select_after_cal(sp, cal_labels=np.zeros(5), pred_means=np.zeros(10), pred_scales=np.ones(10), threshold=0.0, capacity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_test"):
        bh_fcr_intervals(np.ones(5), np.zeros(4), np.ones(4), np.array([0]), n_test=True, q=0.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-bool"):
        bh_fcr_intervals(np.ones(5), np.zeros(4), np.ones(4), np.array([True]), n_test=4, q=0.2)

    with pytest.raises(ValueError, match="not bool"):
        pac_beta_binomial_quantile(np.ones(10), alpha=True, delta=0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_stratum_size"):
        MondrianHorizonCalibrator(min_stratum_size=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not bool"):
        DelayBlockTracker(alpha=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_pending"):
        DelayBlockTracker(max_pending=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        weighted_conformal_quantile(np.ones(5), np.ones(5), alpha=0.1, test_weight=True)
    with pytest.raises(ValueError, match="n_folds"):
        CalSelectPlus().fit(np.ones(20), np.zeros(20, dtype=np.int64), n_folds=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not bool"):
        BettingCUSUM(alpha=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        GuardBandDeferral(-1.0, 1.0, w_guard=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_len"):
        moving_block_bootstrap_ci(np.ones(10), block_len=True)  # type: ignore[arg-type]


def test_non_contiguous_fortran_and_readonly_arrays() -> None:
    """Strided slices, Fortran-order, and write=False arrays execute cleanly without mutating inputs."""
    rng = np.random.default_rng(707)
    base_cal = rng.normal(size=240)[::2]
    base_test = rng.normal(size=80)[::2]
    base_w_cal = rng.uniform(0.5, 2.0, size=240)[::2]
    base_w_test = rng.uniform(0.5, 2.0, size=80)[::2]

    # 2D Fortran-order read-only residual matrix for DelayBlockTracker
    mat_fit = np.asfortranarray(np.abs(rng.normal(size=(80, 3))))
    mat_cal = np.asfortranarray(np.abs(rng.normal(size=(50, 3))))
    mat_test = np.asfortranarray(np.abs(rng.normal(size=(40, 3))))
    for arr in (base_cal, base_test, base_w_cal, base_w_test, mat_fit, mat_cal, mat_test):
        arr.setflags(write=False)

    snap_cal = base_cal.copy()
    snap_mat = mat_test.copy()

    pvals = weighted_lexicographic_pvalues(base_cal, base_test, base_w_cal, base_w_test, rng=0)
    assert pvals.shape == (40,)
    assert np.all(np.isfinite(pvals))
    lo_fcr, hi_fcr = bh_fcr_intervals(np.abs(base_cal), base_test, np.ones(40), np.array([0, 2, 4]), n_test=40, q=0.2)
    assert lo_fcr.shape == (3,)
    assert hi_fcr.shape == (3,)

    # Mondrian on strided read-only arrays
    val_pred_ro = rng.normal(size=120)[::2]
    val_sp_ro = (np.abs(val_pred_ro) + 0.2).copy()
    val_pred_ro.setflags(write=False)
    val_sp_ro.setflags(write=False)
    mon = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=20)
    mon.fit_horizon(
        1,
        base_cal,
        base_cal + 0.1,
        np.abs(base_cal) + 0.2,
        val_pred_returns=val_pred_ro,
        val_raw_spreads=val_sp_ro,
        signed_residuals=True,
    )
    lo_m, hi_m = mon.predict_interval(1, base_test, np.abs(base_test) + 0.2)
    assert lo_m.shape == (40,)
    assert np.all(lo_m <= hi_m)

    # DelayBlockTracker on Fortran read-only 2D arrays
    p_fit = np.arange(80, dtype=np.int64) % 12
    p_cal = np.arange(50, dtype=np.int64) % 12
    p_test = np.arange(40, dtype=np.int64) % 12
    orig = np.arange(40, dtype=np.float64)
    p_fit.setflags(write=False)
    p_cal.setflags(write=False)
    p_test.setflags(write=False)
    orig.setflags(write=False)

    trk = DelayBlockTracker(alpha=0.10, period=12, granularity="phase")
    trk.fit_scale(mat_fit, p_fit)
    trk.calibrate(mat_cal, p_cal)
    q_trk, _ = trk.track(mat_test, p_test, orig, horizon=4)
    assert q_trk.shape == (40, 3)
    assert np.all(np.isfinite(q_trk))

    # Cascade & Metrics on strided read-only arrays
    guard = GuardBandDeferral(-5.0, 5.0, u_ref=0.1, propagate_u_ref=True)
    lo_g = (base_test - 0.5).copy()
    hi_g = (base_test + 0.5).copy()
    lo_g.setflags(write=False)
    hi_g.setflags(write=False)
    dec_b = guard.decide_batch(lo_g, hi_g, u_ai=0.5)
    assert dec_b["decisions"].shape == (40,)
    assert welch_satterthwaite_df(np.array([0.4, 0.3]), np.array([10.0, 20.0])) > 0.0
    m_ci = moving_block_bootstrap_ci(base_cal, block_len=5, n_boot=100, rng=1, circular=True)
    assert m_ci[1] <= m_ci[0] <= m_ci[2]

    np.testing.assert_array_equal(base_cal, snap_cal)
    np.testing.assert_array_equal(mat_test, snap_mat)


@pytest.mark.parametrize("delay_k", [1, 4, 24])
@pytest.mark.parametrize("trailing_shape", [(), (3,)])
def test_delay_block_tracker_offline_online_parity_k_1_4_24(
    delay_k: int,
    trailing_shape: tuple[int, ...],
) -> None:
    """Offline track() and online step()+update() match to atol=1e-12 for K in {1, 4, 24} and 1D/2D shapes."""
    rng = np.random.default_rng(500 + delay_k + len(trailing_shape))
    n_fit, n_cal, n_test = 96, 72, 80
    r_fit = np.abs(rng.normal(size=(n_fit, *trailing_shape)))
    r_cal = np.abs(rng.normal(size=(n_cal, *trailing_shape)))
    r_test = np.abs(rng.normal(size=(n_test, *trailing_shape)))
    p_fit = np.arange(n_fit, dtype=np.int64) % 24
    p_cal = np.arange(n_cal, dtype=np.int64) % 24
    p_test = np.arange(n_test, dtype=np.int64) % 24
    orig = np.arange(n_test, dtype=np.float64)

    # Check both normalize_by_delay=False and normalize_by_delay=True (via matched effective dt_min)
    for norm_delay in (False, True):
        trk = DelayBlockTracker(
            alpha=0.10,
            period=24,
            granularity="phase",
            eta_blk=0.30,
            normalize_by_delay=norm_delay,
        )
        trk.fit_scale(r_fit, p_fit)
        trk.calibrate(r_cal, p_cal)

        q_off, info_off = trk.track(r_test, p_test, orig, horizon=delay_k + 1)
        assert info_off["delay_count"] == (delay_k + 1 if norm_delay else 1)

        # In online mode with step(orig[j]) -> update(orig[j-K], horizon=K, current_timestamp=orig[j]),
        # feedback from j-K affects j+1; setting dt_min = K/(K+1) matches dc = K+1 when norm_delay=True.
        dt_online = float(delay_k) / float(delay_k + 1) if norm_delay else 1.0
        trk.reset_online(dt_min=dt_online)
        q_on = []
        for j in range(n_test):
            q_on.append(trk.step(orig[j], int(p_test[j])))
            if j >= delay_k:
                trk.update(orig[j - delay_k], r_test[j - delay_k], horizon=delay_k, current_timestamp=orig[j])

        np.testing.assert_allclose(np.asarray(q_on, dtype=np.float64), q_off, atol=1e-12, rtol=1e-12)


def test_mutation_invariants_ranks_boundaries_ddof1_and_reserve() -> None:
    """Catch off-by-one conformal ranks, strict vs non-strict inequalities, ddof=1, and CUSUM reserve."""
    # 1. Exact ceil((m + 1) * (1 - alpha)) rank in non-PAC Mondrian & bh_fcr_intervals
    # m = 9, alpha = 0.1 -> ceil(10 * 0.9) = 9 -> max element = 9.0 (floor or n*0.9 would give 8.0)
    cal_vals = np.arange(1.0, 10.0)
    lo_fcr, hi_fcr = bh_fcr_intervals(cal_vals, np.array([0.0]), np.array([1.0]), np.array([0]), n_test=1, q=0.10)
    assert float(hi_fcr[0]) == pytest.approx(9.0)
    assert float(lo_fcr[0]) == pytest.approx(-9.0)

    # m = 9, alpha = 0.1 -> PAC with m=9 cannot certify (0.1, 0.1) -> +inf (must not return finite 9.0)
    assert math.isinf(pac_beta_binomial_quantile(cal_vals, alpha=0.10, delta=0.10))

    # 2. Exact boundary inequalities in bh_select and GuardBandDeferral (w_guard & tolerances)
    # p = [0.05, 0.10] at q = 0.10 -> thresholds [0.05, 0.10]; exact equality must be accepted
    np.testing.assert_array_equal(bh_select(np.array([0.05, 0.10]), q=0.10), np.array([0, 1]))

    guard = GuardBandDeferral(0.0, 10.0, w_guard=1.0)
    assert guard.decide(1.0, 9.0).decision == "accept"
    assert guard.decide(0.999999, 9.0).decision == "defer"
    assert guard.decide(1.0, 9.000001).decision == "defer"
    # Exact touch at tolerance boundary is NOT reject ("<" vs "<=" for hi < T_L / lo > T_U)
    assert guard.decide(-2.0, 0.0).decision == "defer"
    assert guard.decide(-2.0, -1e-9).decision == "reject"
    assert guard.decide(10.0, 12.0).decision == "defer"
    assert guard.decide(10.0 + 1e-9, 12.0).decision == "reject"

    # 3. ddof=1 and no 1/sqrt(T) shrinkage in GuardBandDeferral.decide_from_samples
    samples = np.array([1.0, 3.0, 5.0, 7.0])
    expected_u_ai = float(np.std(samples, ddof=1))
    expected_mean = float(np.mean(samples))
    gd_s = guard.decide_from_samples(samples, q_cal=1.5)
    assert gd_s.u_ai == pytest.approx(expected_u_ai)
    assert gd_s.lower == pytest.approx(expected_mean - 1.5 * expected_u_ai)
    assert gd_s.upper == pytest.approx(expected_mean + 1.5 * expected_u_ai)

    # 4. Exact 1/(t*(t+1)) reserve term in BettingCUSUM.update
    # At t=1, pi_1 = 1/2, budget_1 = 1/2, kappa=0.5, bet_fraction=1.0, p=1.0 -> e_1 = 0.5
    # M_1 = (0 + 0.5) * 0.5 + 0.5 = 0.75 (without reserve/budget split, M_1 would be 0.5 or 1.0)
    cusum = BettingCUSUM(alpha=0.05, kappa=0.5, bet_fraction=1.0, mode="mixture")
    cusum.update(1.0)
    assert cusum.wealth == pytest.approx(0.75)
    # Even after repeated p=1.0 updates, wealth stays strictly positive due to reserve floor
    for _ in range(50):
        cusum.update(1.0)
    assert cusum.wealth > 0.0
