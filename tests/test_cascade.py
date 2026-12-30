"""Black-box acceptance, property, and unit tests for confloop.cascade."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate

from confloop import ConformalCascadeGate, GuardBandDeferral, GuardedLabels, LeakageError
from confloop.cascade import (
    BettingCUSUM,
    CascadeDecision,
    GuardDecision,
    welch_satterthwaite_df,
)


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

    assert alarms / n_streams <= alpha


def test_betting_cusum_multi_kappa_null_fpr_and_shift_delay() -> None:
    """Multi-kappa mixture preserves Ville's inequality under null and adapts across shift strengths."""
    alpha = 0.05
    kappas = (0.25, 0.5, 0.75)
    rng = np.random.default_rng(202606)

    alarms = 0
    n_streams = 250
    for _ in range(n_streams):
        cusum = BettingCUSUM(alpha=alpha, kappa=kappas, mode="mixture")
        assert cusum.kappas == kappas
        assert cusum.kappa == pytest.approx(0.25)
        for p in rng.uniform(0.0, 1.0, size=1500):
            if cusum.update(float(p)):
                alarms += 1
                break
    assert alarms / n_streams <= alpha

    # Mild shift: multi-kappa detects quickly after a stationary prefix
    mix_cusum = BettingCUSUM(alpha=alpha, kappa=kappas, mode="mixture")
    for p in rng.uniform(0.0, 1.0, size=200):
        mix_cusum.update(float(p))
    assert not mix_cusum.alarm

    detected_mix: int | None = None
    for idx, p in enumerate(rng.beta(0.35, 2.5, size=250), start=1):
        if mix_cusum.update(float(p)):
            detected_mix = idx
            break
    assert detected_mix is not None
    assert detected_mix < 150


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


def test_betting_cusum_page_cusum_and_state_dict_roundtrip() -> None:
    rng = np.random.default_rng(42)
    c_page = BettingCUSUM(alpha=0.05, kappa=(0.3, 0.7), mode="page_cusum")
    # Stationary prefix keeps wealth near 1 due to max(1.0, M_{t-1}) restart
    for p in rng.uniform(0.0, 1.0, size=100):
        c_page.update(float(p))
    assert not c_page.alarm

    # Save & restore via JSON roundtrip
    payload = json.loads(json.dumps(c_page.state_dict()))
    restored = BettingCUSUM(alpha=0.1, kappa=0.5, mode="mixture")
    restored.load_state_dict(payload)
    assert restored.alpha == pytest.approx(c_page.alpha)
    assert restored.kappas == c_page.kappas
    assert restored.mode == "page_cusum"
    assert restored.steps == c_page.steps
    assert restored.wealth == pytest.approx(c_page.wealth)

    # Identical trajectory after restore, detecting shift quickly
    detected = None
    for idx, p in enumerate(rng.beta(0.25, 3.0, size=150), start=1):
        a1 = c_page.update(float(p))
        a2 = restored.update(float(p))
        assert a1 == a2
        assert restored.wealth == pytest.approx(c_page.wealth)
        if a1 and detected is None:
            detected = idx
    assert detected is not None
    assert detected < 100

    # Mixture mode checkpoint roundtrip + invalid state_dict rejection
    c_mix = BettingCUSUM(alpha=0.05, kappa=(0.2, 0.6))
    for p in [0.4, 0.02, 0.8]:
        c_mix.update(p)
    mix_restored = BettingCUSUM()
    mix_restored.load_state_dict(c_mix.state_dict())
    assert mix_restored.wealth == pytest.approx(c_mix.wealth)
    assert mix_restored.update(0.01) == c_mix.update(0.01)
    assert mix_restored.wealth == pytest.approx(c_mix.wealth)

    with pytest.raises(KeyError, match="Missing keys"):
        mix_restored.load_state_dict({"alpha": 0.05})
    with pytest.raises(ValueError, match="kappa"):
        BettingCUSUM(kappa=[])


@given(
    p_vals=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=40),
    kappas=st.lists(st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False), min_size=1, max_size=4),
    mode=st.sampled_from(["mixture", "page_cusum"]),
)
@settings(max_examples=40, deadline=None)
def test_betting_cusum_wealth_non_negative_property(
    p_vals: list[float],
    kappas: list[float],
    mode: str,
) -> None:
    cusum = BettingCUSUM(alpha=0.05, kappa=kappas, mode=mode)  # type: ignore[arg-type]
    for p in p_vals:
        cusum.update(p)
        assert math.isfinite(cusum.wealth)
        assert cusum.wealth >= 0.0


@given(
    kappa=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    bet_fraction=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    p_floor=st.floats(min_value=1e-5, max_value=1e-1, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30, deadline=None)
def test_betting_cusum_e_value_expectation_under_uniform_null(
    kappa: float,
    bet_fraction: float,
    p_floor: float,
) -> None:
    """For P ~ Uniform(0, 1), E[e_t] <= 1 exactly for every valid (kappa, bet_fraction, p_floor)."""
    expected_e, _ = integrate.quad(
        lambda p: (1.0 - bet_fraction) + bet_fraction * kappa * (max(p, p_floor) ** (kappa - 1.0)),
        0.0,
        1.0,
        points=[p_floor],
    )
    assert expected_e <= 1.0 + 1e-9


def test_guard_band_deferral_zones_w_guard_and_no_sqrt_shrinkage() -> None:
    guard = GuardBandDeferral(
        tolerance_low=10.0,
        tolerance_high=20.0,
        u_ref=0.2,
        propagate_u_ref=True,
        ref_coverage_factor=2.0,
        min_tur=2.0,
    )

    d_acc = guard.decide(12.0, 18.0, u_ai=0.6)
    assert isinstance(d_acc, GuardDecision)
    assert d_acc.decision == "accept"
    assert d_acc.tur == pytest.approx(3.0)

    d_rej = guard.decide(21.5, 25.0, u_ai=0.6)
    assert d_rej.decision == "reject"

    d_strad = guard.decide(9.5, 11.5, u_ai=0.6)
    assert d_strad.decision == "defer"
    assert d_strad.straddles_low
    assert not d_strad.straddles_high

    d_low_tur = guard.decide(14.0, 16.0, u_ai=0.2)
    assert d_low_tur.decision == "defer"

    # Explicit JCGM 106 guard band w_guard shrinks acceptance zone [T_L + w, T_U - w]
    guard_wb = GuardBandDeferral(10.0, 20.0, w_guard=1.0)
    assert guard_wb.decide(11.0, 19.0).decision == "accept"
    d_gb_defer = guard_wb.decide(10.5, 19.0)
    assert d_gb_defer.decision == "defer"
    assert not d_gb_defer.straddles_low
    assert guard_wb.decide(21.0, 22.0).decision == "reject"

    # Over-wide guard band (> half tolerance width) forbids accept while preserving reject
    guard_wide = GuardBandDeferral(10.0, 20.0, w_guard=6.0)
    assert guard_wide.decide(14.5, 15.5).decision == "defer"
    assert guard_wide.decide(5.0, 8.0).decision == "reject"

    # Zero 1/sqrt(T) shrinkage in decide_from_samples across T=10 vs T=100
    guard_plain = GuardBandDeferral(10.0, 20.0)
    s10 = np.tile(np.array([-1.0, 1.0]), 5) + 15.0
    s100 = np.tile(np.array([-1.0, 1.0]), 50) + 15.0
    u10 = float(np.std(s10, ddof=1))
    u100 = float(np.std(s100, ddof=1))
    res10 = guard_plain.decide_from_samples(s10, q_cal=2.0)
    res100 = guard_plain.decide_from_samples(s100, q_cal=2.0)
    assert (res10.upper - res10.lower) == pytest.approx(2.0 * 2.0 * u10)
    assert (res100.upper - res100.lower) == pytest.approx(2.0 * 2.0 * u100)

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


def test_guard_band_decide_batch_parity() -> None:
    guard = GuardBandDeferral(
        0.0,
        10.0,
        u_ref=0.25,
        propagate_u_ref=True,
        ref_coverage_factor=2.0,
        min_tur=2.0,
        w_guard=0.5,
    )
    lowers = np.array([1.0, -0.2, 10.5, 4.0, -math.inf, 1.0])
    uppers = np.array([9.0, 2.0, 12.0, 6.0, math.inf, 9.0])
    u_ai = np.array([1.0, 1.0, 1.0, 0.2, 1.0, 0.6])

    batch = guard.decide_batch(lowers, uppers, u_ai=u_ai)
    scalar = [guard.decide(float(lo), float(hi), u_ai=float(u)) for lo, hi, u in zip(lowers, uppers, u_ai, strict=True)]

    assert batch["decisions"].tolist() == [s.decision for s in scalar]
    np.testing.assert_allclose(batch["lower"], [s.lower for s in scalar])
    np.testing.assert_allclose(batch["upper"], [s.upper for s in scalar])
    np.testing.assert_allclose(batch["tur"], [s.tur for s in scalar])
    assert batch["straddles_low"].tolist() == [s.straddles_low for s in scalar]
    assert batch["straddles_high"].tolist() == [s.straddles_high for s in scalar]

    # Scalar u_ai and empty batch
    batch_scalar_u = guard.decide_batch(lowers, uppers, u_ai=1.0)
    scalar_u = [guard.decide(float(lo), float(hi), u_ai=1.0) for lo, hi in zip(lowers, uppers, strict=True)]
    assert batch_scalar_u["decisions"].tolist() == [s.decision for s in scalar_u]

    empty = guard.decide_batch([], [], u_ai=[])
    assert empty["decisions"].size == 0
    assert empty["tur"].size == 0

    # u_ai=None allowed when min_tur is None (returns NaN tur)
    guard_no_tur = GuardBandDeferral(0.0, 10.0, u_ref=0.5)
    res_none = guard_no_tur.decide_batch([1.0, 11.0], [2.0, 12.0])
    assert res_none["decisions"].tolist() == ["accept", "reject"]
    assert np.all(np.isnan(res_none["tur"]))


def test_welch_satterthwaite_df_textbook_values() -> None:
    # Equal components: k components with equal u and nu -> nu_eff = k * nu
    assert welch_satterthwaite_df([1.0, 1.0], [5.0, 5.0]) == pytest.approx(10.0)
    # GUM textbook style: u = [0.5, 0.3], nu = [10, 4] -> (0.34)^2 / (0.5^4/10 + 0.3^4/4)
    expected = (0.25 + 0.09) ** 2 / ((0.5**4) / 10.0 + (0.3**4) / 4.0)
    assert welch_satterthwaite_df([0.5, 0.3], [10, 4]) == pytest.approx(expected)
    # Type B component with infinite df contributes zero to denominator
    expected_inf = (1.0 + 0.25) ** 2 / ((1.0**4) / 9.0)
    assert welch_satterthwaite_df([1.0, 0.5], [9.0, math.inf]) == pytest.approx(expected_inf)
    assert math.isinf(welch_satterthwaite_df([1.0, 0.5], [math.inf, math.inf]))

    with pytest.raises(ValueError, match="strictly positive"):
        welch_satterthwaite_df([0.0, 0.0], [5, 5])
    with pytest.raises(ValueError, match="nu_components"):
        welch_satterthwaite_df([1.0], [0.0])


@given(
    mid=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    hw1=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    extra_hw=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    w_guard=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_guard_band_monotonicity_and_sign_flip_symmetry(
    mid: float,
    hw1: float,
    extra_hw: float,
    w_guard: float,
) -> None:
    # Widening interval monotonicity: widening a non-accept interval can never make it accept
    guard = GuardBandDeferral(-10.0, 10.0, w_guard=w_guard)
    lo1, hi1 = mid - hw1, mid + hw1
    lo2, hi2 = lo1 - extra_hw, hi1 + extra_hw
    d1 = guard.decide(lo1, hi1)
    d2 = guard.decide(lo2, hi2)
    if d1.decision != "accept":
        assert d2.decision != "accept"

    # Symmetric sign-flip symmetry around 0
    d_flip = guard.decide(-hi1, -lo1)
    assert d_flip.decision == d1.decision
    assert d_flip.straddles_low == d1.straddles_high
    assert d_flip.straddles_high == d1.straddles_low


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

    dec_fast = gate.route(p_value=0.5, residual=0.3, threshold=1.0, interval=(2.0, 8.0))
    assert isinstance(dec_fast, CascadeDecision)
    assert dec_fast.tier == "fast"
    assert dec_fast.reason == "guard_band_accept"

    dec_defer = gate.route(p_value=0.5, residual=0.3, threshold=1.0, interval=(9.0, 11.0))
    assert dec_defer.tier == "slow"
    assert dec_defer.reason == "guard_band_defer"

    dec_1 = gate.route(p_value=0.5, residual=1.2, threshold=1.0, interval=(2.0, 8.0), backup_uncertainty=1.0)
    assert dec_1.tier == "fast"
    dec_2 = gate.route(p_value=0.5, residual=1.2, threshold=1.0, interval=(2.0, 8.0), backup_uncertainty=1.0)
    assert dec_2.tier == "backup"
    assert dec_2.reason == "residual_streak_alarm"

    dec_oos = gate.route(p_value=0.5, residual=1.2, threshold=1.0, interval=(2.0, 8.0), backup_uncertainty=2.0)
    assert dec_oos.tier == "slow"
    assert dec_oos.reason == "shift_alarm_backup_oos"

    gate.reset()
    dec_after_reset = gate.route(p_value=0.5, residual=0.2, threshold=1.0, interval=(2.0, 8.0))
    assert dec_after_reset.tier == "fast"

    gate_no_backup = ConformalCascadeGate(cusum=BettingCUSUM(alpha=0.05), confirm_windows=1, allow_backup=False)
    dec_no_bak = gate_no_backup.route(p_value=0.5, residual=2.0, threshold=1.0)
    assert dec_no_bak.tier == "slow"
    assert dec_no_bak.reason == "shift_alarm_no_backup"


@pytest.mark.parametrize("mode", ["mixture", "page_cusum"])
@pytest.mark.parametrize("kappa", [0.5, (0.25, 0.5, 0.75)])
def test_betting_cusum_update_batch_matches_scalar_update(
    mode: str,
    kappa: float | tuple[float, ...],
) -> None:
    rng = np.random.default_rng(202612)
    p_stream = np.concatenate([rng.uniform(0.05, 1.0, size=60), rng.beta(0.3, 3.0, size=25)])
    c_scalar = BettingCUSUM(alpha=0.05, kappa=kappa, mode=mode)  # type: ignore[arg-type]
    c_batch = BettingCUSUM(alpha=0.05, kappa=kappa, mode=mode)  # type: ignore[arg-type]

    scalar_alarms = np.array([c_scalar.update(float(p)) for p in p_stream], dtype=np.bool_)
    batch_alarms = c_batch.update_batch(p_stream)

    np.testing.assert_array_equal(batch_alarms, scalar_alarms)
    assert c_batch.steps == c_scalar.steps
    assert c_batch.wealth == pytest.approx(c_scalar.wealth, rel=1e-12, abs=1e-12)
    assert c_batch.state_dict()["reserves"] == pytest.approx(c_scalar.state_dict()["reserves"], rel=1e-12)
    assert c_batch.state_dict()["wealths"] == pytest.approx(c_scalar.state_dict()["wealths"], rel=1e-12)

    assert c_batch.update_batch([]).shape == (0,)
    with pytest.raises(ValueError, match="p_values"):
        c_batch.update_batch([0.2, 1.2])
    with pytest.raises(LeakageError):
        c_batch.update_batch(GuardedLabels(p_stream))  # type: ignore[arg-type]


def test_cascade_gate_route_exception_atomicity() -> None:
    cusum = BettingCUSUM(alpha=0.05)
    guard = GuardBandDeferral(0.0, 10.0, u_ref=0.5, min_tur=2.0)
    gate = ConformalCascadeGate(cusum=cusum, guard_band=guard, confirm_windows=2)

    gate.route(p_value=0.4, residual=2.0, threshold=1.0, interval=(2.0, 8.0), u_ai=2.0)
    steps_before = cusum.steps
    wealth_before = cusum.wealth
    streak_before = gate.violation_streak

    for bad_kwargs, pattern in (
        ({"p_value": 0.01, "residual": 2.0, "threshold": 1.0, "interval": (2.0,)}, "2-tuple"),
        ({"p_value": 0.01, "residual": 2.0, "threshold": 1.0, "interval": (8.0, 2.0), "u_ai": 2.0}, "lower"),
        ({"p_value": 0.01, "residual": 2.0, "threshold": 1.0, "interval": (2.0, 8.0)}, "u_ai"),
        ({"p_value": 0.01, "residual": 2.0, "threshold": 1.0, "backup_uncertainty": -1.0}, "backup_uncertainty"),
    ):
        with pytest.raises(ValueError, match=pattern):
            gate.route(**bad_kwargs)  # type: ignore[arg-type]
        assert cusum.steps == steps_before
        assert cusum.wealth == pytest.approx(wealth_before)
        assert gate.violation_streak == streak_before


def test_online_conformal_pvalue_and_betting_cusum_ville() -> None:
    from confloop import BettingCUSUM as TopBettingCUSUM
    from confloop import online_conformal_pvalue

    assert TopBettingCUSUM is BettingCUSUM
    # Empty history returns tie_key directly
    assert online_conformal_pvalue([], 1.5, tie_key=0.4) == pytest.approx(0.4)
    # past=[1.0, 2.0, 2.0, 4.0], curr=2.0 -> n_gt=1, n_eq=2 -> (1 + 0.5 * 3) / 5 = 0.5
    assert online_conformal_pvalue([1.0, 2.0, 2.0, 4.0], 2.0, tie_key=0.5) == pytest.approx(0.5)
    # Positional rng argument matches keyword rng= with identical seed
    p_pos = online_conformal_pvalue([1.0, 2.0, 2.0, 4.0], 2.0, np.random.default_rng(7))
    p_kw = online_conformal_pvalue([1.0, 2.0, 2.0, 4.0], 2.0, rng=np.random.default_rng(7))
    assert p_pos == pytest.approx(p_kw)
    assert 0.0 < p_pos <= 1.0
    with pytest.raises(LeakageError):
        online_conformal_pvalue(GuardedLabels([1.0, 2.0]), 1.5)  # type: ignore[arg-type]

    # Sequential smoothed online p-values obey Ville's bound <= alpha under exchangeable null
    rng = np.random.default_rng(2026)
    alpha = 0.05
    n_trials, n_steps = 200, 120
    false_alarms = 0
    for _ in range(n_trials):
        scores = rng.normal(size=n_steps)
        cusum = BettingCUSUM(alpha=alpha, kappa=0.5, mode="mixture")
        for t in range(n_steps):
            p_t = online_conformal_pvalue(scores[:t], float(scores[t]), rng)
            if cusum.update(p_t):
                false_alarms += 1
                break
    assert false_alarms / n_trials <= alpha + 0.04


def test_online_vs_fixed_split_conformal_pvalues_ville_bound() -> None:
    """Fixed-calibration split p-values violate Ville's bound (> 2*alpha), while online p-values stay <= alpha."""
    from confloop import online_conformal_pvalue

    rng = np.random.default_rng(202607)
    alpha = 0.05
    n_trials = 300
    n_steps = 200
    m_cal = 25

    fa_online = 0
    fa_fixed = 0
    for _ in range(n_trials):
        scores = rng.normal(size=n_steps)
        cusum_online = BettingCUSUM(alpha=alpha, mode="mixture")
        for t in range(n_steps):
            if cusum_online.update(online_conformal_pvalue(scores[:t], float(scores[t]), rng)):
                fa_online += 1
                break

        cal_scores = rng.normal(size=m_cal)
        stream_scores = rng.normal(size=n_steps)
        cusum_fixed = BettingCUSUM(alpha=alpha, mode="mixture")
        for t in range(n_steps):
            s_t = float(stream_scores[t])
            n_gt = int(np.sum(cal_scores > s_t))
            n_eq = int(np.sum(cal_scores == s_t))
            u_t = float(rng.uniform(0.0, 1.0))
            p_fixed = (n_gt + u_t * (n_eq + 1)) / (m_cal + 1)
            if cusum_fixed.update(p_fixed):
                fa_fixed += 1
                break

    online_rate = fa_online / n_trials
    fixed_rate = fa_fixed / n_trials
    assert online_rate <= alpha + 0.02
    assert fixed_rate > 2.0 * alpha
