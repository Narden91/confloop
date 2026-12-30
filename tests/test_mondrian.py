"""Black-box acceptance and unit tests for confloop.mondrian."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from confloop import MondrianHorizonCalibrator, pac_beta_binomial_quantile
from confloop.contracts import GuardedLabels, LeakageError
from confloop.mondrian import MondrianTable


def _reference_pac_beta_binomial_quantile(scores: np.ndarray, alpha: float, delta: float) -> float:
    m, target = scores.size, 1.0 - delta
    log_q, log_a, lgamma_m1 = math.log(1.0 - alpha), math.log(alpha), math.lgamma(m + 1)
    ordered, cdf = np.sort(scores), 0.0
    for j in range(m):
        cdf += math.exp(
            min(
                lgamma_m1 - math.lgamma(j + 1) - math.lgamma(m - j + 1) + j * log_q + (m - j) * log_a,
                0.0,
            )
        )
        if cdf >= target:
            return float(ordered[j])
    return math.inf


def test_pac_beta_binomial_quantile_1000_mc_draws() -> None:
    """1,000 Monte Carlo calibration draws verify P(Cov >= 1 - alpha) >= 1 - delta."""
    alpha = 0.10
    delta = 0.05
    m_cal = 250
    n_draws = 1000

    rng = np.random.default_rng(202601)
    test_scores = rng.exponential(scale=1.0, size=5000)

    pass_count = 0
    for _ in range(n_draws):
        cal_scores = rng.exponential(scale=1.0, size=m_cal)
        q_pac = pac_beta_binomial_quantile(cal_scores, alpha=alpha, delta=delta)
        assert math.isfinite(q_pac)
        cov = float(np.mean(test_scores <= q_pac))
        if cov >= 1.0 - alpha:
            pass_count += 1

    assert pass_count / n_draws >= 1.0 - delta

    # Insufficient sample count returns +inf
    assert math.isinf(pac_beta_binomial_quantile(np.array([1.0, 2.0, 3.0]), alpha=0.10, delta=0.05))

    with pytest.raises(ValueError, match="empty"):
        pac_beta_binomial_quantile(np.empty(0), alpha=0.10, delta=0.05)


def test_pac_beta_binomial_quantile_differential_and_large_m() -> None:
    """O(log m) betainc binary search matches direct Binomial PMF sum and handles m = 200_000."""
    rng = np.random.default_rng(919)
    for m in (1, 2, 7, 35, 120, 350, 500):
        scores = rng.uniform(0.0, 10.0, size=m)
        for alpha in (0.01, 0.10, 0.25, 0.50):
            for delta in (0.01, 0.05, 0.20):
                got = pac_beta_binomial_quantile(scores, alpha=alpha, delta=delta)
                ref = _reference_pac_beta_binomial_quantile(scores, alpha=alpha, delta=delta)
                if math.isinf(ref):
                    assert math.isinf(got)
                else:
                    assert got == pytest.approx(ref, rel=0.0, abs=0.0)

    large_scores = np.linspace(0.0, 1.0, 200_000, dtype=np.float64)
    large_scores.setflags(write=False)
    q_tight = pac_beta_binomial_quantile(large_scores, alpha=0.10, delta=0.01)
    q_loose = pac_beta_binomial_quantile(large_scores, alpha=0.10, delta=0.20)
    assert math.isfinite(q_tight)
    assert math.isfinite(q_loose)
    assert q_tight >= q_loose
    assert 0.899 <= q_tight <= 0.905


@given(
    scores=arrays(
        dtype=np.float64,
        shape=st.integers(min_value=20, max_value=120),
        elements=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    ),
    alpha1=st.floats(min_value=0.02, max_value=0.45),
    alpha2=st.floats(min_value=0.02, max_value=0.45),
    delta1=st.floats(min_value=0.02, max_value=0.45),
    delta2=st.floats(min_value=0.02, max_value=0.45),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=60)
def test_pac_quantile_monotonicity_and_permutation_invariance(
    scores: np.ndarray,
    alpha1: float,
    alpha2: float,
    delta1: float,
    delta2: float,
    seed: int,
) -> None:
    a_lo, a_hi = min(alpha1, alpha2), max(alpha1, alpha2)
    d_lo, d_hi = min(delta1, delta2), max(delta1, delta2)

    q_alo = pac_beta_binomial_quantile(scores, alpha=a_lo, delta=d_lo)
    q_ahi = pac_beta_binomial_quantile(scores, alpha=a_hi, delta=d_lo)
    assert q_alo >= q_ahi

    q_dhi = pac_beta_binomial_quantile(scores, alpha=a_lo, delta=d_hi)
    assert q_alo >= q_dhi

    perm = np.random.default_rng(seed).permutation(scores)
    assert pac_beta_binomial_quantile(perm, alpha=a_lo, delta=d_lo) == pac_beta_binomial_quantile(
        scores, alpha=a_lo, delta=d_lo
    )


@given(
    n_cal=st.integers(min_value=120, max_value=240),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=25)
def test_mondrian_properties_predict_interval_and_table_roundtrip(n_cal: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    pred = rng.normal(0.0, 2.0, size=n_cal)
    spread = rng.uniform(0.1, 2.0, size=n_cal)
    y = pred + rng.normal(0.0, 0.5, size=n_cal) * spread

    cal = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    with pytest.warns(UserWarning, match="val_pred_returns"):
        tbl = cal.fit_horizon(1, pred, y, spread)

    test_p = rng.normal(0.0, 2.0, size=30)
    test_s = rng.uniform(0.1, 2.0, size=30)
    widths = cal.scale(1, test_p, test_s)
    lo, hi = cal.predict_interval(1, test_p, test_s)
    np.testing.assert_allclose(hi - test_p, widths)
    np.testing.assert_allclose(test_p - lo, widths)

    restored = MondrianTable.from_dict(json.loads(json.dumps(tbl.to_dict())))
    np.testing.assert_allclose(restored.scale(test_p, test_s), tbl.scale(test_p, test_s))
    assert not restored.bin_edges.flags.writeable
    assert not restored.scales.flags.writeable


def test_mondrian_per_stratum_minimum_coverage() -> None:
    rng = np.random.default_rng(101)
    n_cal, n_val, n_test = 640, 200, 1200

    def _sample(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred = rng.uniform(-3.0, 3.0, size=n)
        spread = 0.3 + 0.4 * np.abs(pred)
        noise = rng.normal(0.0, spread)
        target = pred + noise
        return pred, target, spread

    cal_pred, cal_y, cal_spread = _sample(n_cal)
    val_pred, _, val_spread = _sample(n_val)
    test_pred, test_y, test_spread = _sample(n_test)

    calibrator = MondrianHorizonCalibrator(
        n_strata=4,
        alpha=0.10,
        delta=0.05,
        min_stratum_size=40,
    )
    table = calibrator.fit_horizon(
        horizon=5,
        pred_returns=cal_pred,
        target_returns=cal_y,
        raw_spreads=cal_spread,
        unit_ids=[f"cal_{i}" for i in range(n_cal)],
        val_pred_returns=val_pred,
        val_raw_spreads=val_spread,
        val_unit_ids=[f"val_{i}" for i in range(n_val)],
    )
    assert table.num_strata == 4
    assert table.u1_scale is None
    assert table.u2_scale is None

    lower, upper = calibrator.predict_interval(
        5,
        test_pred,
        test_spread,
        unit_ids=[f"test_{i}" for i in range(n_test)],
    )
    assert np.all(lower <= upper)

    cov_by_stratum = calibrator.stratum_coverage(
        5,
        test_pred,
        test_y,
        test_spread,
        unit_ids=[f"test_{i}" for i in range(n_test)],
    )
    assert len(cov_by_stratum) == 4
    assert min(cov_by_stratum.values()) >= 1.0 - 0.10 - 0.02


def test_mondrian_cal_val_only_scale_and_edge_fitting() -> None:
    rng = np.random.default_rng(303)
    n_cal, n_val = 300, 150

    cal_pred = rng.normal(0.0, 1.0, size=n_cal)
    val_pred = rng.normal(0.0, 1.0, size=n_val)
    cal_u1 = rng.uniform(0.5, 1.5, size=n_cal)
    cal_u2 = rng.uniform(2.0, 6.0, size=n_cal)
    val_u1 = rng.uniform(0.5, 1.5, size=n_val)
    val_u2 = rng.uniform(2.0, 6.0, size=n_val)
    cal_y = cal_pred + 0.5 * rng.normal(size=n_cal) * np.hypot(cal_u1, cal_u2 / 4.0)

    calibrator = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    with pytest.raises(RuntimeError, match="scale"):
        calibrator.combine_uncertainty(np.array([1.0]), np.array([2.0]))

    table = calibrator.fit_horizon(
        horizon=1,
        pred_returns=cal_pred,
        target_returns=cal_y,
        u1=cal_u1,
        u2=cal_u2,
        unit_ids=range(n_cal),
        val_pred_returns=val_pred,
        val_u1=val_u1,
        val_u2=val_u2,
        val_unit_ids=range(n_cal, n_cal + n_val),
    )
    assert table.u1_scale is not None
    assert table.u2_scale is not None
    expected_s1 = float(np.median(val_u1))
    expected_s2 = float(np.median(val_u2))
    assert table.u1_scale == pytest.approx(expected_s1)
    assert table.u2_scale == pytest.approx(expected_s2)

    # Test batch values never affect fitted scales
    probe_u1 = np.array([1.0, 100.0])
    probe_u2 = np.array([4.0, 1000.0])
    c1 = calibrator.combine_uncertainty(probe_u1[:1], probe_u2[:1], horizon=1)
    c2 = calibrator.combine_uncertainty(probe_u1, probe_u2, horizon=1)[:1]
    np.testing.assert_allclose(c1, c2)


def test_mondrian_table_to_dict_from_dict_roundtrip_and_schema_version() -> None:
    rng = np.random.default_rng(55)
    n_cal, n_val = 240, 80
    pred = rng.normal(size=n_cal)
    u1 = rng.uniform(0.2, 1.0, size=n_cal)
    u2 = rng.uniform(0.5, 2.0, size=n_cal)
    y = pred + rng.normal(scale=0.5, size=n_cal)
    val_pred = rng.normal(size=n_val)
    val_u1 = rng.uniform(0.2, 1.0, size=n_val)
    val_u2 = rng.uniform(0.5, 2.0, size=n_val)

    calibrator = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    table = calibrator.fit_horizon(
        horizon=3,
        pred_returns=pred,
        target_returns=y,
        u1=u1,
        u2=u2,
        unit_ids=[f"ep_{i}" for i in range(n_cal)],
        val_pred_returns=val_pred,
        val_u1=val_u1,
        val_u2=val_u2,
        val_unit_ids=[f"val_{i}" for i in range(n_val)],
    )

    raw_dict = table.to_dict()
    assert raw_dict["schema_version"] == 1
    payload = json.loads(json.dumps(raw_dict))
    restored = MondrianTable.from_dict(payload)

    assert restored.horizon == table.horizon
    assert restored.alpha == table.alpha
    assert restored.delta == table.delta
    assert restored.num_strata == table.num_strata
    assert restored.stratum_counts == table.stratum_counts
    assert restored.spread_floor == pytest.approx(table.spread_floor)
    assert restored.u_max == pytest.approx(table.u_max)
    assert restored.u1_scale == pytest.approx(table.u1_scale)
    assert restored.u2_scale == pytest.approx(table.u2_scale)
    assert restored.asymmetric is False
    np.testing.assert_allclose(restored.bin_edges, table.bin_edges)
    np.testing.assert_allclose(restored.scales, table.scales)

    # Backwards-compatible default when schema_version is absent
    legacy_payload = dict(payload)
    legacy_payload.pop("schema_version")
    legacy_restored = MondrianTable.from_dict(legacy_payload)
    np.testing.assert_allclose(legacy_restored.scales, table.scales)

    # Unknown schema_version is rejected
    bad_payload = dict(payload)
    bad_payload["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        MondrianTable.from_dict(bad_payload)

    test_pred = np.array([-1.0, 0.0, 1.5])
    test_spread = np.array([0.4, 0.8, 1.2])
    np.testing.assert_allclose(
        restored.scale(test_pred, test_spread),
        table.scale(test_pred, test_spread),
    )


def test_mondrian_asymmetric_signed_residuals_and_cqr_bounds() -> None:
    rng = np.random.default_rng(808)
    n_cal, n_val, n_test = 600, 120, 1000
    pred = rng.uniform(-2.0, 2.0, size=n_cal)
    spread = np.full(n_cal, 0.5)
    # Strongly right-skewed noise: mostly small negative errors, heavy positive tail
    noise = (rng.exponential(scale=1.5, size=n_cal) - 0.3) * spread
    y = pred + noise
    val_pred = rng.uniform(-2.0, 2.0, size=n_val)
    val_spread = np.full(n_val, 0.5)

    cal = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    tbl = cal.fit_horizon(
        horizon=2,
        pred_returns=pred,
        target_returns=y,
        raw_spreads=spread,
        val_pred_returns=val_pred,
        val_raw_spreads=val_spread,
        signed_residuals=True,
    )
    assert tbl.asymmetric is True
    assert tbl.scales_lower is not None
    assert tbl.scales_upper is not None
    assert not tbl.scales_lower.flags.writeable
    assert not tbl.scales_upper.flags.writeable
    np.testing.assert_allclose(tbl.scales, np.maximum(tbl.scales_lower, tbl.scales_upper))
    assert np.all(tbl.scales_upper > tbl.scales_lower)

    test_pred = rng.uniform(-2.0, 2.0, size=n_test)
    test_spread = np.full(n_test, 0.5)
    test_y = test_pred + (rng.exponential(scale=1.5, size=n_test) - 0.3) * test_spread

    lo_w, hi_w = tbl.scale_bounds(test_pred, test_spread)
    lo, hi = cal.predict_interval(2, test_pred, test_spread)
    np.testing.assert_allclose(lo, test_pred - lo_w)
    np.testing.assert_allclose(hi, test_pred + hi_w)
    assert np.all(lo <= hi)

    cov = cal.stratum_coverage(2, test_pred, test_y, test_spread)
    assert min(cov.values()) >= 1.0 - 0.10 - 0.02

    # Round-trip preserves asymmetric bounds
    restored_tbl = MondrianTable.from_dict(json.loads(json.dumps(tbl.to_dict())))
    assert restored_tbl.asymmetric is True
    r_lo_w, r_hi_w = restored_tbl.scale_bounds(test_pred, test_spread)
    np.testing.assert_allclose(r_lo_w, lo_w)
    np.testing.assert_allclose(r_hi_w, hi_w)


def test_mondrian_calibrator_to_dict_from_dict_roundtrip() -> None:
    rng = np.random.default_rng(909)
    n_cal, n_val = 240, 80
    pred = rng.normal(size=n_cal)
    u1 = rng.uniform(0.3, 1.2, size=n_cal)
    u2 = rng.uniform(1.0, 4.0, size=n_cal)
    y = pred + rng.normal(scale=0.6, size=n_cal)
    val_pred = rng.normal(size=n_val)
    val_u1 = rng.uniform(0.3, 1.2, size=n_val)
    val_u2 = rng.uniform(1.0, 4.0, size=n_val)

    cal = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    cal.fit_uncertainty_scales(u1, u2, unit_ids=[f"sc_{i}" for i in range(n_cal)])
    cal.fit_horizon(
        1,
        pred,
        y,
        u1=u1,
        u2=u2,
        unit_ids=[f"h1_{i}" for i in range(n_cal)],
        val_pred_returns=val_pred,
        val_u1=val_u1,
        val_u2=val_u2,
        val_unit_ids=[f"val_h1_{i}" for i in range(n_val)],
    )
    cal.fit_horizon(
        4,
        pred,
        y,
        raw_spreads=np.ones(n_cal),
        signed_residuals=True,
        unit_ids=[f"h4_{i}" for i in range(n_cal)],
        val_pred_returns=val_pred,
        val_raw_spreads=np.ones(n_val),
        val_unit_ids=[f"val_h4_{i}" for i in range(n_val)],
    )

    # Default omits unit IDs
    anon_dict = cal.to_dict()
    assert anon_dict["schema_version"] == 1
    assert "fitted_unit_ids" not in anon_dict
    assert "seen_scale_units" not in anon_dict
    restored_anon = MondrianHorizonCalibrator.from_dict(json.loads(json.dumps(anon_dict)))
    assert restored_anon.horizons == (1, 4)
    assert restored_anon.fitted_unit_ids_[1] == frozenset()

    test_p = np.array([-1.0, 0.0, 1.2])
    test_s = np.array([0.4, 0.8, 1.1])
    lo1, hi1 = cal.predict_interval(4, test_p, test_s)
    lo2, hi2 = restored_anon.predict_interval(4, test_p, test_s)
    np.testing.assert_allclose(lo1, lo2)
    np.testing.assert_allclose(hi1, hi2)
    np.testing.assert_allclose(
        cal.combine_uncertainty(np.array([0.5, 1.0]), np.array([2.0, 3.0])),
        restored_anon.combine_uncertainty(np.array([0.5, 1.0]), np.array([2.0, 3.0])),
    )

    # include_unit_ids=True preserves frozensets and scale unit tracking
    full_dict = cal.to_dict(include_unit_ids=True)
    restored_full = MondrianHorizonCalibrator.from_dict(json.loads(json.dumps(full_dict)))
    expected_h1_ids = {f"h1_{i}" for i in range(n_cal)} | {f"val_h1_{i}" for i in range(n_val)}
    assert restored_full.fitted_unit_ids_[1] == frozenset(expected_h1_ids)
    assert "sc_0" in restored_full._seen_scale_units
    with pytest.raises(ValueError, match="Overlapping"):
        restored_full.predict_interval(1, test_p, test_s, unit_ids=["h1_0", "t1", "t2"])

    # Non-JSON-primitive unit IDs raise TypeError when include_unit_ids=True
    cal_tuple = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    cal_tuple.fit_horizon(
        1,
        pred,
        y,
        np.ones(n_cal),
        unit_ids=[("ep", i) for i in range(n_cal)],
        val_pred_returns=val_pred,
        val_raw_spreads=np.ones(n_val),
        val_unit_ids=[("val", i) for i in range(n_val)],
    )
    with pytest.raises(TypeError, match="JSON primitives"):
        cal_tuple.to_dict(include_unit_ids=True)

    bad_cal = dict(anon_dict)
    bad_cal["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        MondrianHorizonCalibrator.from_dict(bad_cal)


def test_mondrian_duplicate_overlapping_guarded_and_readonly_inputs() -> None:
    rng = np.random.default_rng(77)
    n_cal = 200
    pred = rng.normal(size=n_cal)
    spread = np.ones(n_cal)
    y = pred + 0.2 * rng.normal(size=n_cal)
    pred.setflags(write=False)
    spread.setflags(write=False)
    y.setflags(write=False)

    calibrator = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)

    # Boolean / GuardedLabels validation
    with pytest.raises(ValueError, match="n_strata"):
        MondrianHorizonCalibrator(n_strata=True)  # type: ignore[arg-type]
    with pytest.raises(LeakageError):
        calibrator.fit_horizon(1, pred, GuardedLabels(y), spread)

    # Intra-split duplicate unit IDs
    dup_ids = [f"u_{i}" for i in range(n_cal - 1)] + ["u_0"]
    with pytest.raises(ValueError, match="Duplicate"):
        calibrator.fit_horizon(1, pred, y, spread, unit_ids=dup_ids)

    # Overlapping cal/val unit IDs
    cal_ids = [f"u_{i}" for i in range(n_cal)]
    val_ids = ["u_0"] + [f"v_{i}" for i in range(39)]
    with pytest.raises(ValueError, match="Overlapping"):
        calibrator.fit_horizon(
            1,
            pred,
            y,
            spread,
            unit_ids=cal_ids,
            val_pred_returns=pred[:40],
            val_raw_spreads=spread[:40],
            val_unit_ids=val_ids,
        )

    # Valid fit on read-only arrays then overlapping test unit_ids
    val_pred_ro = rng.normal(size=80)
    val_spread_ro = np.ones(80)
    val_pred_ro.setflags(write=False)
    val_spread_ro.setflags(write=False)
    calibrator.fit_horizon(
        1,
        pred,
        y,
        spread,
        unit_ids=cal_ids,
        val_pred_returns=val_pred_ro,
        val_raw_spreads=val_spread_ro,
        val_unit_ids=[f"val_{i}" for i in range(80)],
    )
    with pytest.raises(ValueError, match="Overlapping"):
        calibrator.scale(1, pred[:5], spread[:5], unit_ids=["u_1", "t1", "t2", "t3", "t4"])
    with pytest.raises(ValueError, match="Overlapping"):
        calibrator.predict_interval(1, pred[:2], spread[:2], unit_ids=["u_2", "t5"])
    with pytest.raises(ValueError, match="Overlapping"):
        calibrator.stratum_coverage(1, pred[:2], y[:2], spread[:2], unit_ids=["u_3", "t6"])

    # Explicit override allowed
    lo, hi = calibrator.predict_interval(
        1,
        pred[:2],
        spread[:2],
        unit_ids=["u_2", "t5"],
        allow_overlapping_units=True,
    )
    assert lo.shape == (2,)
    assert hi.shape == (2,)


def test_mondrian_table_from_dict_rejects_malformed_schema() -> None:
    rng = np.random.default_rng(12)
    pred = rng.normal(size=120)
    spread = np.ones(120)
    y = pred + 0.3 * rng.normal(size=120)
    cal = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    with pytest.warns(UserWarning, match="val_pred_returns"):
        base = cal.fit_horizon(1, pred, y, spread, signed_residuals=True).to_dict()

    for key, bad_val in (
        ("horizon", 0),
        ("alpha", 1.5),
        ("num_strata", 0),
        ("bin_edges", [0.0]),
        ("bin_edges", [1.0, -1.0]),
        ("scales", [1.0, 2.0]),
        ("scales", [-0.1, 1.0, 1.0]),
        ("stratum_counts", [40, 40]),
        ("spread_floor", 0.0),
        ("scales_lower", [1.0]),
        ("scales_upper", [1.0, 2.0]),
    ):
        bad = dict(base)
        bad[key] = bad_val
        with pytest.raises(ValueError, match=key):
            MondrianTable.from_dict(bad)


@pytest.mark.parametrize("use_pac", [False, True])
@pytest.mark.parametrize("signed_residuals", [False, True])
def test_mondrian_single_sort_scales_match_direct_quantiles(
    use_pac: bool,
    signed_residuals: bool,
) -> None:
    rng = np.random.default_rng(4242)
    n_cal = 240
    pred = rng.normal(size=n_cal)
    spread = rng.uniform(0.2, 1.0, size=n_cal)
    y = pred + (rng.exponential(scale=1.0, size=n_cal) - 0.5) * spread

    alpha, delta = 0.10, (0.10 if use_pac else None)
    val_pred = rng.normal(size=100)
    val_spread = rng.uniform(0.2, 1.0, size=100)
    cal = MondrianHorizonCalibrator(n_strata=3, alpha=alpha, delta=delta, min_stratum_size=40)
    tbl = cal.fit_horizon(
        1,
        pred,
        y,
        spread,
        val_pred_returns=val_pred,
        val_raw_spreads=val_spread,
        use_pac=use_pac,
        signed_residuals=signed_residuals,
    )
    assert tbl.cal_scores is not None

    if signed_residuals:
        assert tbl.scales_lower is not None
        assert tbl.scales_upper is not None
        alpha_tail = 0.5 * alpha
        dg_tail = 0.5 * (0.10 / len(tbl.cal_scores))
        for g_idx, sg in enumerate(tbl.cal_scores):
            if use_pac:
                ref_hi = pac_beta_binomial_quantile(sg, alpha_tail, dg_tail)
                ref_lo = pac_beta_binomial_quantile(-sg, alpha_tail, dg_tail)
            else:
                k = math.ceil((sg.size + 1) * (1.0 - alpha_tail))
                ref_hi = math.inf if k > sg.size else float(np.sort(sg)[k - 1])
                ref_lo = math.inf if k > sg.size else float(np.sort(-sg)[k - 1])
            assert tbl.scales_upper[g_idx] == ref_hi
            assert tbl.scales_lower[g_idx] == ref_lo
    else:
        dg = 0.10 / len(tbl.cal_scores)
        for g_idx, sg in enumerate(tbl.cal_scores):
            if use_pac:
                ref = pac_beta_binomial_quantile(sg, alpha, dg)
            else:
                k = math.ceil((sg.size + 1) * (1.0 - alpha))
                ref = math.inf if k > sg.size else float(np.sort(sg)[k - 1])
            assert tbl.scales[g_idx] == ref


@pytest.mark.parametrize("use_pac", [False, True])
def test_mondrian_signed_residuals_rejects_alpha_ge_half(use_pac: bool) -> None:
    rng = np.random.default_rng(5150)
    pred = rng.normal(size=160)
    spread = np.ones(160)
    y = pred + 0.3 * rng.normal(size=160)
    val_pred = rng.normal(size=60)
    val_spread = np.ones(60)
    delta = 0.10 if use_pac else None

    for bad_alpha in (0.5, 0.6):
        cal_bad = MondrianHorizonCalibrator(n_strata=2, alpha=bad_alpha, delta=delta, min_stratum_size=30)
        with pytest.raises(ValueError, match="signed_residuals=True"):
            cal_bad.fit_horizon(
                1,
                pred,
                y,
                spread,
                val_pred_returns=val_pred,
                val_raw_spreads=val_spread,
                use_pac=use_pac,
                signed_residuals=True,
            )

    cal_ok = MondrianHorizonCalibrator(n_strata=2, alpha=0.49, delta=delta, min_stratum_size=30)
    tbl_ok = cal_ok.fit_horizon(
        1,
        pred,
        y,
        spread,
        val_pred_returns=val_pred,
        val_raw_spreads=val_spread,
        use_pac=use_pac,
        signed_residuals=True,
    )
    assert tbl_ok.asymmetric is True


def test_mondrian_warns_on_dcal_edge_fallback() -> None:
    rng = np.random.default_rng(6161)
    pred = rng.normal(size=160)
    spread = np.ones(160)
    y = pred + 0.3 * rng.normal(size=160)

    # Validation split far in one tail causes val_edges to leave a bin below min_stratum_size -> D_cal fallback
    cal_val_fb = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    with pytest.warns(UserWarning, match="bin_edges"):
        tbl_val_fb = cal_val_fb.fit_horizon(
            1,
            pred,
            y,
            spread,
            val_pred_returns=np.full(60, 100.0),
            val_raw_spreads=np.ones(60),
        )
    assert tbl_val_fb.num_strata == 3

    # Explicit bin_edges leaving outer bins empty also triggers D_cal fallback and UserWarning
    cal_edge_fb = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    with pytest.warns(UserWarning, match="bin_edges"):
        tbl_edge_fb = cal_edge_fb.fit_horizon(
            1,
            pred,
            y,
            spread,
            bin_edges=np.array([-100.0, 100.0]),
            spread_floor=0.1,
        )
    assert tbl_edge_fb.num_strata == 3
