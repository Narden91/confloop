"""Black-box acceptance and unit tests for confloop.cascade."""

from __future__ import annotations

import math

import numpy as np
import pytest

from confloop import ConformalCascadeGate, GuardBandDeferral
from confloop.cascade import BettingCUSUM, CascadeDecision, GuardDecision


def test_betting_cusum_optional_stopping_false_alarm_under_null() -> None:
    """Empirical false-alarm rate <= alpha across optional stopping times t in [1, 2000]."""
    alpha = 0.05
    n_streams = 300
    t_max = 2000
    rng = np.random.default_rng(202605)

    alarms = 0
    for _ in range(n_streams):
        cusum = BettingCUSUM(alpha=alpha)
        assert cusum.wealth == pytest.approx(1.0)
        assert cusum.threshold == pytest.approx(1.0 / alpha)
        assert not cusum.alarm

        pvals = rng.uniform(0.0, 1.0, size=t_max)
        for p in pvals:
            if cusum.update(float(p)):
                alarms += 1
                break
            assert cusum.wealth >= 0.0

    far = alarms / n_streams
    assert far <= alpha


def test_betting_cusum_detects_post_change_shift_and_resets() -> None:
    rng = np.random.default_rng(88)
    cusum = BettingCUSUM(alpha=0.05)

    for p in rng.uniform(0.0, 1.0, size=150):
        cusum.update(float(p))
    assert not cusum.alarm

    detected_at: int | None = None
    for idx, p in enumerate(rng.beta(0.25, 3.0, size=200), start=1):
        if cusum.update(float(p)):
            detected_at = idx
            break

    assert detected_at is not None
    assert detected_at < 150
    assert cusum.alarm

    cusum.reset()
    assert cusum.wealth == pytest.approx(1.0)
    assert not cusum.alarm
    assert cusum.steps == 0


def test_guard_band_deferral_zones_and_no_sqrt_shrinkage() -> None:
    guard = GuardBandDeferral(
        tolerance_low=10.0,
        tolerance_high=20.0,
        u_ref=0.2,
        propagate_u_ref=True,
        ref_coverage_factor=2.0,
        min_tur=2.0,
    )

    # Inside [10, 20] with sufficient TUR -> accept
    d_acc = guard.decide(12.0, 18.0, u_ai=0.6)
    assert isinstance(d_acc, GuardDecision)
    assert d_acc.decision == "accept"
    assert d_acc.tur == pytest.approx(3.0)

    # Strictly outside -> reject
    d_rej = guard.decide(21.5, 25.0, u_ai=0.6)
    assert d_rej.decision == "reject"

    # Straddling T_L or T_U -> defer
    d_strad = guard.decide(9.5, 11.5, u_ai=0.6)
    assert d_strad.decision == "defer"
    assert d_strad.straddles_low
    assert not d_strad.straddles_high

    # Low TUR forces defer even inside tolerance band
    d_low_tur = guard.decide(14.0, 16.0, u_ai=0.2)
    assert d_low_tur.decision == "defer"

    # Verify zero 1/sqrt(T) shrinkage in decide_from_samples across T=10 vs T=100
    guard_plain = GuardBandDeferral(10.0, 20.0)
    s10 = np.tile(np.array([-1.0, 1.0]), 5) + 15.0
    s100 = np.tile(np.array([-1.0, 1.0]), 50) + 15.0
    u10 = float(np.std(s10, ddof=1))
    u100 = float(np.std(s100, ddof=1))
    res10 = guard_plain.decide_from_samples(s10, q_cal=2.0)
    res100 = guard_plain.decide_from_samples(s100, q_cal=2.0)
    assert (res10.upper - res10.lower) == pytest.approx(2.0 * 2.0 * u10)
    assert (res100.upper - res100.lower) == pytest.approx(2.0 * 2.0 * u100)

    # Edge cases: q_cal=+inf with zero-variance ensemble, and (-inf, +inf) with u_ref > 0
    res_inf_q = guard.decide_from_samples(np.full(5, 15.0), q_cal=math.inf)
    assert res_inf_q.decision == "defer"
    assert res_inf_q.lower == -math.inf
    assert res_inf_q.upper == math.inf

    res_inf_bounds = guard.decide(-math.inf, math.inf, u_ai=1.0)
    assert res_inf_bounds.decision == "defer"
    assert res_inf_bounds.lower == -math.inf
    assert res_inf_bounds.upper == math.inf

    assert guard.decide_set(["ok"]) == "accept"
    assert guard.decide_set([]) == "defer"
    assert guard.decide_set(["a", "b"]) == "defer"


def test_conformal_cascade_gate_three_tier_routing() -> None:
    cusum = BettingCUSUM(alpha=0.05)
    guard = GuardBandDeferral(0.0, 10.0)
    gate = ConformalCascadeGate(
        cusum=cusum,
        guard_band=guard,
        confirm_windows=2,
        tau_oos=1.5,
        allow_backup=True,
    )

    # Nominal non-straddling -> fast
    dec_fast = gate.route(p_value=0.5, residual=0.3, threshold=1.0, interval=(2.0, 8.0))
    assert isinstance(dec_fast, CascadeDecision)
    assert dec_fast.tier == "fast"
    assert dec_fast.reason == "guard_band_accept"

    # Guard-band straddle -> slow (Priority 1)
    dec_defer = gate.route(p_value=0.5, residual=0.3, threshold=1.0, interval=(9.0, 11.0))
    assert dec_defer.tier == "slow"
    assert dec_defer.reason == "guard_band_defer"

    # 2 consecutive residual violations trigger backup when backup_uncertainty <= tau_oos
    dec_1 = gate.route(p_value=0.5, residual=1.2, threshold=1.0, interval=(2.0, 8.0), backup_uncertainty=1.0)
    assert dec_1.tier == "fast"
    dec_2 = gate.route(p_value=0.5, residual=1.2, threshold=1.0, interval=(2.0, 8.0), backup_uncertainty=1.0)
    assert dec_2.tier == "backup"
    assert dec_2.reason == "residual_streak_alarm"

    # Backup OOS escalates to slow
    dec_oos = gate.route(p_value=0.5, residual=1.2, threshold=1.0, interval=(2.0, 8.0), backup_uncertainty=2.0)
    assert dec_oos.tier == "slow"
    assert dec_oos.reason == "shift_alarm_backup_oos"

    # Reset clears streak and cusum
    gate.reset()
    dec_after_reset = gate.route(p_value=0.5, residual=0.2, threshold=1.0, interval=(2.0, 8.0))
    assert dec_after_reset.tier == "fast"

    # Disallow backup routes alarm straight to slow
    gate_no_backup = ConformalCascadeGate(cusum=BettingCUSUM(alpha=0.05), confirm_windows=1, allow_backup=False)
    dec_no_bak = gate_no_backup.route(p_value=0.5, residual=2.0, threshold=1.0)
    assert dec_no_bak.tier == "slow"
    assert dec_no_bak.reason == "shift_alarm_no_backup"
