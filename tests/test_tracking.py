"""Black-box acceptance and unit tests for confloop.tracking."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from confloop import CalSelectPlus, DelayBlockTracker, weighted_conformal_quantile
from confloop._contracts import GuardedLabels, LeakageError
from confloop.tracking import MatchedClockControls


def _generate_periodic_shift_series(
    n_total: int,
    *,
    period: int = 24,
    seed: int = 0,
    mid_shift_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n_total, dtype=np.int64)
    phases = idx % period
    wkday = (idx // period) % 7
    # Heavy 15x periodic variance profile across hours of day
    phase_sigma = 0.25 + 3.5 * (np.sin(2.0 * np.pi * phases / period) ** 4)
    if mid_shift_idx is not None:
        phase_sigma = np.where(idx >= mid_shift_idx, phase_sigma * 2.5, phase_sigma)
    residuals = np.abs(rng.normal(0.0, phase_sigma))
    timestamps = idx.astype(np.float64)
    return residuals, phases, wkday, timestamps


@pytest.mark.parametrize("horizon", [1, 24, 96])
def test_delay_block_tracker_zero_blowups_across_delays(horizon: int) -> None:
    n_fit, n_cal, n_test = 480, 240, 960
    res, ph, wk, ts = _generate_periodic_shift_series(
        n_fit + n_cal + n_test,
        seed=100 + horizon,
        mid_shift_idx=n_fit + n_cal + n_test // 2,
    )

    tracker = DelayBlockTracker(alpha=0.10, period=24, eta_blk=0.30, normalize_by_delay=True)
    tracker.fit_scale(res[:n_fit], ph[:n_fit], fit_wkday_phases=wk[:n_fit], fit_timestamps=ts[:n_fit])
    tracker.calibrate(
        res[n_fit : n_fit + n_cal],
        ph[n_fit : n_fit + n_cal],
        cal_wkday_phases=wk[n_fit : n_fit + n_cal],
        cal_timestamps=ts[n_fit : n_fit + n_cal],
    )

    test_res = res[n_fit + n_cal :]
    test_ph = ph[n_fit + n_cal :]
    test_wk = wk[n_fit + n_cal :]
    test_ts = ts[n_fit + n_cal :]

    q_out, info = tracker.track(
        test_res,
        test_ph,
        test_ts,
        horizon=horizon,
        test_wkday_phases=test_wk,
    )
    assert q_out.shape == (n_test,)
    assert np.all(np.isfinite(q_out))
    assert np.all(q_out >= 0.0)
    # No blowup under heavy periodic variance shift: intervals stay bounded
    assert float(np.max(q_out)) < 60.0
    assert info["delay_count"] == horizon
    assert info["dropped_pending_count"] == 0
    cov = float(np.mean(test_res <= q_out))
    assert 0.78 <= cov <= 0.98


def test_delay_block_tracker_long_run_coverage_error_o_1_over_neff() -> None:
    horizon = 24
    alpha = 0.10
    n_fit, n_cal = 480, 240
    lengths = [240, 960, 3840]
    errors: list[float] = []

    res_all, ph_all, wk_all, ts_all = _generate_periodic_shift_series(
        n_fit + n_cal + lengths[-1],
        seed=42,
        mid_shift_idx=n_fit + n_cal + 60,
    )

    tracker = DelayBlockTracker(alpha=alpha, period=24, eta_blk=0.30, normalize_by_delay=True)
    tracker.fit_scale(res_all[:n_fit], ph_all[:n_fit], fit_wkday_phases=wk_all[:n_fit], fit_timestamps=ts_all[:n_fit])
    tracker.calibrate(
        res_all[n_fit : n_fit + n_cal],
        ph_all[n_fit : n_fit + n_cal],
        cal_wkday_phases=wk_all[n_fit : n_fit + n_cal],
        cal_timestamps=ts_all[n_fit : n_fit + n_cal],
    )

    for length in lengths:
        sl = slice(n_fit + n_cal, n_fit + n_cal + length)
        q_out, _ = tracker.track(res_all[sl], ph_all[sl], ts_all[sl], horizon=horizon, test_wkday_phases=wk_all[sl])
        cov_err = abs(float(np.mean(res_all[sl] <= q_out)) - (1.0 - alpha))
        errors.append(cov_err)

    # Long-run error shrinks as N_eff = T / K grows and obeys O(1 / N_eff)
    assert errors[-1] < errors[1] < errors[0]
    assert errors[-1] < 0.035
    n_eff_long = lengths[-1] / horizon
    assert errors[-1] * n_eff_long <= 6.0


def test_delay_block_tracker_future_timestamp_and_online_leakage() -> None:
    res, ph, wk, ts = _generate_periodic_shift_series(300, seed=9)
    tracker = DelayBlockTracker(alpha=0.10, period=24)
    tracker.fit_scale(res[:180], ph[:180], fit_wkday_phases=wk[:180], fit_timestamps=ts[:180])

    # Calibration timestamps overlapping fit timestamps must raise
    with pytest.raises((LeakageError, ValueError)):
        tracker.calibrate(res[150:240], ph[150:240], cal_timestamps=ts[150:240])

    tracker.calibrate(res[180:240], ph[180:240], cal_wkday_phases=wk[180:240], cal_timestamps=ts[180:240])
    tracker.reset_online(dt_min=1.0)

    # update() before any step() must raise
    with pytest.raises((LeakageError, ValueError)):
        tracker.update(origin_timestamp=0.0, observed_score=0.5, horizon=1, current_timestamp=1.0)

    q0 = tracker.step(timestamp=10.0, phase=int(ph[240]), wkday_phase=int(wk[240]))
    assert math.isfinite(float(q0))

    # Backward/duplicate timestamp in step() must raise
    with pytest.raises((LeakageError, ValueError)):
        tracker.step(timestamp=10.0, phase=1)

    tracker.step(timestamp=11.0, phase=int(ph[241]), wkday_phase=int(wk[241]))
    tracker.step(timestamp=12.0, phase=int(ph[242]), wkday_phase=int(wk[242]))

    # Future-timestamp leakage: origin + horizon > current_timestamp
    with pytest.raises((LeakageError, ValueError)):
        tracker.update(origin_timestamp=10.0, observed_score=1.0, horizon=5, current_timestamp=12.0)

    # Future-timestamp leakage: origin > current_timestamp
    with pytest.raises((LeakageError, ValueError)):
        tracker.update(origin_timestamp=15.0, observed_score=1.0, horizon=1, current_timestamp=12.0)

    # Unstepped origin timestamp must raise
    with pytest.raises((LeakageError, ValueError)):
        tracker.update(origin_timestamp=9.0, observed_score=1.0, horizon=1, current_timestamp=12.0)

    # Valid causal update succeeds; duplicate consumption of same origin raises
    tracker.update(origin_timestamp=10.0, observed_score=float(res[240]), horizon=2, current_timestamp=12.0)
    with pytest.raises((LeakageError, ValueError)):
        tracker.update(origin_timestamp=10.0, observed_score=float(res[240]), horizon=2, current_timestamp=12.0)


def test_delay_block_tracker_datetime64_1ns_and_timedelta64_horizon() -> None:
    n_fit, n_cal, n_test = 120, 80, 100
    res, ph, wk, _ = _generate_periodic_shift_series(n_fit + n_cal + n_test, seed=31)
    base_ns = np.datetime64("2026-12-28T09:00:00.000000000")
    ts_1ns = base_ns + np.arange(n_fit + n_cal + n_test, dtype="timedelta64[ns]")

    tracker = DelayBlockTracker(alpha=0.10, period=24, eta_blk=0.30, normalize_by_delay=True)
    tracker.fit_scale(res[:n_fit], ph[:n_fit], fit_wkday_phases=wk[:n_fit], fit_timestamps=ts_1ns[:n_fit])

    # 1-ns overlap between fit and cal raises LeakageError
    with pytest.raises(LeakageError):
        tracker.calibrate(
            res[n_fit - 1 : n_fit + n_cal - 1],
            ph[n_fit - 1 : n_fit + n_cal - 1],
            cal_wkday_phases=wk[n_fit - 1 : n_fit + n_cal - 1],
            cal_timestamps=ts_1ns[n_fit - 1 : n_fit + n_cal - 1],
        )

    tracker.calibrate(
        res[n_fit : n_fit + n_cal],
        ph[n_fit : n_fit + n_cal],
        cal_wkday_phases=wk[n_fit : n_fit + n_cal],
        cal_timestamps=ts_1ns[n_fit : n_fit + n_cal],
    )

    q_out, info = tracker.track(
        res[n_fit + n_cal :],
        ph[n_fit + n_cal :],
        ts_1ns[n_fit + n_cal :],
        horizon=np.timedelta64(5, "ns"),
        test_wkday_phases=wk[n_fit + n_cal :],
    )
    assert q_out.shape == (n_test,)
    assert info["delay_count"] == 5

    # Online step/update/expire_before with 1-ns datetime64[ns] timestamps
    tracker.reset_online(dt_min=np.timedelta64(1, "ns"))
    for j in range(10):
        tracker.step(ts_1ns[n_fit + n_cal + j], int(ph[n_fit + n_cal + j]), wkday_phase=int(wk[n_fit + n_cal + j]))

    # Unresolved horizon on 1-ns timestamps raises LeakageError
    with pytest.raises(LeakageError):
        tracker.update(
            ts_1ns[n_fit + n_cal + 6],
            float(res[n_fit + n_cal + 6]),
            horizon=np.timedelta64(5, "ns"),
            current_timestamp=ts_1ns[n_fit + n_cal + 9],
        )

    # Resolved update succeeds
    tracker.update(
        ts_1ns[n_fit + n_cal + 4],
        float(res[n_fit + n_cal + 4]),
        horizon=np.timedelta64(5, "ns"),
        current_timestamp=ts_1ns[n_fit + n_cal + 9],
    )
    dropped = tracker.expire_before(ts_1ns[n_fit + n_cal + 3])
    assert dropped == 3
    assert tracker.dropped_pending_count_ == 3

    # Hourly datetime64 timestamps + timedelta64(24, "h") horizon => delay_count == 24
    ts_hourly = np.datetime64("2026-12-28T09:00:00", "ns") + np.arange(n_test, dtype="timedelta64[h]").astype(
        "timedelta64[ns]"
    )
    _, info_h = tracker.track(
        res[n_fit + n_cal :],
        ph[n_fit + n_cal :],
        ts_hourly,
        horizon=np.timedelta64(24, "h"),
        test_wkday_phases=wk[n_fit + n_cal :],
    )
    assert info_h["delay_count"] == 24

    # Mixing datetime64 and numeric timestamps strictly raises ValueError
    with pytest.raises(ValueError, match="mix"):
        tracker.track(
            res[n_fit + n_cal :],
            ph[n_fit + n_cal :],
            np.arange(n_test, dtype=np.float64),
            horizon=2,
            test_wkday_phases=wk[n_fit + n_cal :],
        )
    with pytest.raises(ValueError, match="mix"):
        tracker.step(100.0, 0, wkday_phase=0)

    # timedelta64 horizon forbidden on numeric tracker
    num_tracker = DelayBlockTracker(alpha=0.10, period=24)
    num_tracker.fit_scale(res[:n_fit], ph[:n_fit], fit_timestamps=np.arange(n_fit, dtype=np.float64))
    num_tracker.calibrate(res[n_fit : n_fit + n_cal], ph[n_fit : n_fit + n_cal])
    with pytest.raises(ValueError, match="timedelta64"):
        num_tracker.track(
            res[n_fit + n_cal :],
            ph[n_fit + n_cal :],
            np.arange(n_test, dtype=np.float64),
            horizon=np.timedelta64(1, "h"),
        )


def test_delay_block_tracker_max_pending_expire_before_and_timestamp_tol() -> None:
    res, ph, wk, ts = _generate_periodic_shift_series(320, seed=71)
    tracker = DelayBlockTracker(alpha=0.10, period=24, max_pending=5, timestamp_tol=0.25)
    tracker.fit_scale(res[:160], ph[:160], fit_wkday_phases=wk[:160], fit_timestamps=ts[:160])
    tracker.calibrate(res[160:240], ph[160:240], cal_wkday_phases=wk[160:240], cal_timestamps=ts[160:240])
    tracker.reset_online(dt_min=1.0)

    # Simulate stream with missing feedback -> pending queue stays bounded at max_pending=5
    for k in range(12):
        tracker.step(float(k), int(ph[240 + k]), wkday_phase=int(wk[240 + k]))
        assert len(tracker._pending) <= 5
    assert tracker.dropped_pending_count_ == 7

    # Expire older entries explicitly
    assert tracker.expire_before(9.0) == 2
    assert tracker.dropped_pending_count_ == 9

    # Pending keys now: 9.0, 10.0, 11.0
    # Dual causal non-lookahead check: matched_ts=10.0, origin_ts=9.8, horizon=2, cur=11.0
    # Note origin_ts + 2 = 11.8 > 11.0 (caught), AND test boundary cur=11.9 where
    # origin_ts + 2 = 11.8 <= 11.9 (would pass origin check!) but matched_ts + 2 = 12.0 > 11.9!
    tracker.step(11.9, int(ph[252]), wkday_phase=int(wk[252]))
    with pytest.raises(LeakageError):
        tracker.update(9.8, float(res[250]), horizon=2, current_timestamp=11.9)

    # Ambiguous tolerance match (two pending entries within 0.25 of 11.85: 11.9 and 12.0)
    tracker.step(12.0, int(ph[253]), wkday_phase=int(wk[253]))
    tracker.step(13.0, int(ph[254]), wkday_phase=int(wk[254]))
    with pytest.raises(ValueError, match="Ambiguous"):
        tracker.update(11.85, float(res[250]), horizon=1, current_timestamp=13.0)

    # step(13.0) reached max_pending=5 and evicted 9.0 FIFO (dropped_pending_count_ == 10);
    # pending keys are now 10.0, 11.0, 11.9, 12.0, 13.0
    assert tracker.dropped_pending_count_ == 10
    tracker.update(10.1, float(res[250]), horizon=2, current_timestamp=13.0)
    assert 10.0 not in tracker._pending

    # reset_online() resets dropped_pending_count_
    tracker.reset_online()
    assert tracker.dropped_pending_count_ == 0


@pytest.mark.parametrize("horizon", [1, 4, 24])
@pytest.mark.parametrize("is_2d", [False, True])
def test_delay_block_tracker_offline_online_parity_exact_k(horizon: int, is_2d: bool) -> None:
    rng = np.random.default_rng(1000 + horizon + int(is_2d))
    n_fit, n_cal, n_steps = 80, 50, 60
    shape_fit = (n_fit, 2) if is_2d else (n_fit,)
    shape_cal = (n_cal, 2) if is_2d else (n_cal,)
    shape_test = (n_steps, 2) if is_2d else (n_steps,)

    r_fit = np.abs(rng.normal(0.0, 1.0, size=shape_fit))
    r_cal = np.abs(rng.normal(0.0, 1.0, size=shape_cal))
    r_test = np.abs(rng.normal(0.0, 1.0, size=shape_test))
    p_fit = np.arange(n_fit, dtype=np.int64) % 24
    p_cal = np.arange(n_cal, dtype=np.int64) % 24
    p_test = np.arange(n_steps, dtype=np.int64) % 24
    orig = np.arange(n_steps, dtype=np.float64)

    tracker = DelayBlockTracker(
        alpha=0.10, period=24, granularity="phase", eta_blk=0.30, normalize_by_delay=False
    )
    tracker.fit_scale(r_fit, p_fit)
    tracker.calibrate(r_cal, p_cal)

    q_offline, _ = tracker.track(r_test, p_test, orig, horizon=horizon + 1)
    tracker.reset_online(dt_min=1.0)
    q_online = []
    for j in range(n_steps):
        q_online.append(tracker.step(orig[j], int(p_test[j])))
        if j >= horizon:
            tracker.update(orig[j - horizon], r_test[j - horizon], horizon=horizon, current_timestamp=orig[j])

    np.testing.assert_allclose(np.asarray(q_online, dtype=np.float64), q_offline, atol=1e-12, rtol=1e-12)


@given(
    n_steps=st.integers(min_value=15, max_value=45),
    horizon=st.sampled_from([1, 4, 12]),
    is_2d=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=25)
def test_delay_block_tracker_offline_online_parity(
    n_steps: int, horizon: int, is_2d: bool, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    n_fit, n_cal = 60, 40
    shape_fit = (n_fit, 2) if is_2d else (n_fit,)
    shape_cal = (n_cal, 2) if is_2d else (n_cal,)
    shape_test = (n_steps, 2) if is_2d else (n_steps,)

    r_fit = np.abs(rng.normal(0.0, 1.0, size=shape_fit))
    r_cal = np.abs(rng.normal(0.0, 1.0, size=shape_cal))
    r_test = np.abs(rng.normal(0.0, 1.0, size=shape_test))
    r_fit.setflags(write=False)
    r_cal.setflags(write=False)
    r_test.setflags(write=False)

    p_fit = np.arange(n_fit, dtype=np.int64) % 24
    p_cal = np.arange(n_cal, dtype=np.int64) % 24
    p_test = np.arange(n_steps, dtype=np.int64) % 24
    orig = np.arange(n_steps, dtype=np.float64)

    tracker = DelayBlockTracker(
        alpha=0.10, period=24, granularity="phase", eta_blk=0.30, normalize_by_delay=False
    )
    tracker.fit_scale(r_fit, p_fit)
    tracker.calibrate(r_cal, p_cal)

    # In track(), feedback resolving at orig[j] updates before emitting hw[j];
    # in online step() -> update(..., current_timestamp=orig[j]), feedback updates for j + 1.
    q_offline, _ = tracker.track(r_test, p_test, orig, horizon=horizon + 1)

    tracker.reset_online(dt_min=1.0)
    q_online = []
    for j in range(n_steps):
        hw = tracker.step(orig[j], int(p_test[j]))
        q_online.append(hw)
        if j >= horizon:
            tracker.update(orig[j - horizon], r_test[j - horizon], horizon=horizon, current_timestamp=orig[j])

    np.testing.assert_allclose(np.asarray(q_online, dtype=np.float64), q_offline, atol=1e-12, rtol=1e-12)


def test_calselect_plus_and_matched_clock_controls() -> None:
    res, ph, wk, ts = _generate_periodic_shift_series(600, seed=17)

    csp = CalSelectPlus(alpha=0.10, period=24, coarse_groups=5)
    csp.fit(res[:480], ph[:480], full_wkday_phases=wk[:480], timestamps=ts[:480])
    hw = csp.half_widths(ph[480:], test_wkday_phases=wk[480:])
    assert hw.shape == (120,)
    assert np.all(np.isfinite(hw) & (hw > 0.0))

    # Multi-fold chronological CV mode
    csp_cv = CalSelectPlus(alpha=0.10, period=24, coarse_groups=5)
    csp_cv.fit(res[:480], ph[:480], full_wkday_phases=wk[:480], timestamps=ts[:480], n_folds=3)
    hw_cv = csp_cv.half_widths(ph[480:], test_wkday_phases=wk[480:])
    assert hw_cv.shape == (120,)
    assert np.all(np.isfinite(hw_cv) & (hw_cv > 0.0))

    # Non-lookahead check: n_folds=2 uses expanding chronological folds
    # fold 0: [0, 160) -> [160, 320), fold 1: [0, 320) -> [320, 480).
    csp_2fold = CalSelectPlus(alpha=0.10, period=24, coarse_groups=5).fit(
        res[:480], ph[:480], full_wkday_phases=wk[:480], n_folds=2
    )
    csp_f0 = CalSelectPlus(alpha=0.10, period=24, coarse_groups=5).fit(
        res[:320], ph[:320], full_wkday_phases=wk[:320], n_folds=1
    )
    csp_f1 = CalSelectPlus(alpha=0.10, period=24, coarse_groups=5).fit(
        res[:480],
        ph[:480],
        full_wkday_phases=wk[:480],
        conditioning_indices=np.arange(0, 320),
        paired_indices=np.arange(320, 480),
    )
    for key, val in csp_2fold.validation_scores_.items():
        assert val == pytest.approx(0.5 * (csp_f0.validation_scores_[key] + csp_f1.validation_scores_[key]))

    with pytest.raises(ValueError, match="n_folds"):
        csp_cv.fit(res[:480], ph[:480], n_folds=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_folds"):
        csp_cv.fit(
            res[:480],
            ph[:480],
            conditioning_indices=np.arange(0, 240),
            paired_indices=np.arange(240, 480),
            n_folds=2,
        )

    # Non-monotonic timestamps raise ValueError
    bad_ts = ts[:480].copy()
    bad_ts[50] = bad_ts[49] - 1.0
    with pytest.raises(ValueError, match=r"timestamps|increasing|chronological"):
        csp.fit(res[:480], ph[:480], timestamps=bad_ts)

    all_controls = MatchedClockControls.fit_all(
        res[:480],
        ph[:480],
        alpha=0.10,
        period=24,
        wkday_phases=wk[:480],
        timestamps=ts[:480],
    )
    assert set(all_controls.keys()) >= {"coarse", "T", "week_phase_2T"}
    for ctrl in all_controls.values():
        hw_c = ctrl.half_widths(ph[480:], wkday_phases=wk[480:])
        assert hw_c.shape == (120,)
        assert np.all(np.isfinite(hw_c) & (hw_c >= 0.0))

    # Verify alias mode names are accepted
    alias_ctrl = MatchedClockControls(alpha=0.10, mode="WeekPhase 2T").fit(
        res[:480],
        ph[:480],
        wkday_phases=wk[:480],
    )
    assert alias_ctrl.half_widths(ph[480:], wkday_phases=wk[480:]).shape == (120,)


def test_weighted_conformal_quantile_uniform_and_chunked_parity() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    weights = np.ones(5)
    # With n=5, uniform weights, alpha=0.2: ceil(6 * 0.8) = 5 -> 5.0
    q_uni = weighted_conformal_quantile(scores, weights, alpha=0.20)
    assert float(q_uni) == pytest.approx(5.0)

    # Insufficient weight when test_weight dominates -> +inf unless cap_at_max=True
    q_inf = weighted_conformal_quantile(scores, weights, alpha=0.10, test_weight=10.0)
    assert math.isinf(float(q_inf))
    assert float(q_inf) > 0.0
    q_cap = weighted_conformal_quantile(scores, weights, alpha=0.10, test_weight=10.0, cap_at_max=True)
    assert float(q_cap) == pytest.approx(5.0)

    # Multi-target / batched weight matrix (T=2, n=5) with 2D scores (5, 2)
    scores_2d = np.column_stack([scores, scores * 2.0])
    w_mat = np.array([[1.0, 1.0, 1.0, 1.0, 1.0], [5.0, 1.0, 1.0, 1.0, 1.0]])
    q_mat = np.asarray(weighted_conformal_quantile(scores_2d, w_mat, alpha=0.20, test_weight=1.0))
    assert q_mat.shape == (2, 2)
    np.testing.assert_allclose(q_mat[1], np.array([4.0, 8.0]))

    # Multi-chunk 1D vectorized path matches 2D (n, 1) path bit-for-bit
    rng = np.random.default_rng(1234)
    n_cal, nq = 600, 4500  # 600 * 4500 = 2.7M > 2M chunk threshold
    s1d = rng.uniform(0.0, 10.0, size=n_cal)
    w_big = rng.uniform(0.1, 2.0, size=(nq, n_cal))
    q_1d = np.asarray(weighted_conformal_quantile(s1d, w_big, alpha=0.10))
    q_2d = np.asarray(weighted_conformal_quantile(s1d[:, None], w_big, alpha=0.10))[:, 0]
    np.testing.assert_array_equal(q_1d, q_2d)

    # Exponential decay weights default to test_weight=1.0 (Barber et al., 2023)
    decay_w = 0.99 ** np.arange(50, 0, -1, dtype=np.float64)
    decay_s = np.linspace(0.0, 10.0, 50)
    assert float(weighted_conformal_quantile(decay_s, decay_w, alpha=0.10)) == pytest.approx(
        float(weighted_conformal_quantile(decay_s, decay_w, alpha=0.10, test_weight=1.0))
    )

    with pytest.raises(LeakageError):
        weighted_conformal_quantile(GuardedLabels(scores), weights, alpha=0.20)


@given(
    scores=arrays(
        dtype=np.float64,
        shape=st.integers(min_value=5, max_value=40),
        elements=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    ),
    scale=st.floats(min_value=0.01, max_value=50.0),
    w_scale=st.floats(min_value=0.01, max_value=50.0),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=50)
def test_weighted_conformal_quantile_scale_and_weight_invariance(
    scores: np.ndarray, scale: float, w_scale: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.1, 5.0, size=scores.size)
    q_base = float(weighted_conformal_quantile(scores, weights, alpha=0.15, test_weight=1.0))
    q_scaled_s = float(weighted_conformal_quantile(scores * scale, weights, alpha=0.15, test_weight=1.0))
    q_scaled_w = float(weighted_conformal_quantile(scores, weights * w_scale, alpha=0.15, test_weight=w_scale))

    if math.isinf(q_base):
        assert math.isinf(q_scaled_s)
        assert math.isinf(q_scaled_w)
    else:
        assert q_scaled_s == pytest.approx(scale * q_base, rel=1e-12, abs=1e-12)
        assert q_scaled_w == pytest.approx(q_base, rel=1e-12, abs=1e-12)


def _reference_barber2023_weighted_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    *,
    cap_at_max: bool = False,
) -> float:
    """Independent reference implementation of Barber et al. (2023) Eq. (2) with w_{n+1} = 1."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = w[order]
    norm_weights = w_sorted / (float(np.sum(w_sorted)) + 1.0)
    cdf = np.cumsum(norm_weights)
    target = 1.0 - alpha - 1e-12
    hits = np.flatnonzero(cdf >= target)
    if hits.size == 0:
        return float(s_sorted[-1]) if cap_at_max else math.inf
    return float(s_sorted[int(hits[0])])


def test_weighted_conformal_quantile_barber2023_reference_parity() -> None:
    """Default test_weight=None matches Barber et al. (2023) Eq. (2) (w_{n+1}=1) exactly."""
    rng = np.random.default_rng(202305)
    alpha = 0.10
    n = 60
    scores_1d = rng.uniform(0.0, 15.0, size=n)

    # 1) Uniform weights, 2) exponential decay (rho=0.99), 3) heterogeneous weights with zeros
    w_uniform = np.ones(n, dtype=np.float64)
    w_decay = 0.99 ** np.arange(n, 0, -1, dtype=np.float64)
    w_hetero = rng.uniform(0.0, 3.0, size=n)
    w_hetero[::10] = 0.0

    for label, w_vec in (("uniform", w_uniform), ("decay_0.99", w_decay), ("hetero", w_hetero)):
        got = float(weighted_conformal_quantile(scores_1d, w_vec, alpha))
        ref = _reference_barber2023_weighted_quantile(scores_1d, w_vec, alpha)
        assert got == pytest.approx(ref, rel=0.0, abs=0.0), label

    # 4) Batched (T, n) queries on both 1D and 2D (n, C) score matrices
    w_batch = np.vstack([w_uniform, w_decay, w_hetero])
    got_batch_1d = np.asarray(weighted_conformal_quantile(scores_1d, w_batch, alpha))
    ref_batch_1d = np.array(
        [_reference_barber2023_weighted_quantile(scores_1d, w_batch[t], alpha) for t in range(3)],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(got_batch_1d, ref_batch_1d)

    scores_2d = np.column_stack([scores_1d, scores_1d * 2.5 + 1.0])
    got_batch_2d = np.asarray(weighted_conformal_quantile(scores_2d, w_batch, alpha))
    assert got_batch_2d.shape == (3, 2)
    for t in range(3):
        for c in range(2):
            ref_tc = _reference_barber2023_weighted_quantile(scores_2d[:, c], w_batch[t], alpha)
            assert got_batch_2d[t, c] == pytest.approx(ref_tc, rel=0.0, abs=0.0)

    # 5) Small calibration weight mass -> +inf by default, max(scores) when cap_at_max=True
    small_w = np.full(5, 0.2)  # sum(w) = 1.0 -> sum(w)/(sum(w)+1) = 0.5 < 0.9
    small_s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    got_inf = float(weighted_conformal_quantile(small_s, small_w, alpha))
    ref_inf = _reference_barber2023_weighted_quantile(small_s, small_w, alpha, cap_at_max=False)
    assert math.isinf(got_inf)
    assert math.isinf(ref_inf)
    got_cap = float(weighted_conformal_quantile(small_s, small_w, alpha, cap_at_max=True))
    ref_cap = _reference_barber2023_weighted_quantile(small_s, small_w, alpha, cap_at_max=True)
    assert got_cap == pytest.approx(ref_cap, rel=0.0, abs=0.0)
    assert got_cap == pytest.approx(5.0)
