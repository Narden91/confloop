"""Black-box acceptance and unit tests for confloop.mondrian."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from confloop import MondrianHorizonCalibrator, pac_beta_binomial_quantile
from confloop.mondrian import MondrianTable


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


def test_mondrian_table_to_dict_from_dict_roundtrip() -> None:
    rng = np.random.default_rng(55)
    n_cal = 240
    pred = rng.normal(size=n_cal)
    u1 = rng.uniform(0.2, 1.0, size=n_cal)
    u2 = rng.uniform(0.5, 2.0, size=n_cal)
    y = pred + rng.normal(scale=0.5, size=n_cal)

    calibrator = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)
    table = calibrator.fit_horizon(
        horizon=3,
        pred_returns=pred,
        target_returns=y,
        u1=u1,
        u2=u2,
        unit_ids=[f"ep_{i}" for i in range(n_cal)],
    )

    payload = json.loads(json.dumps(table.to_dict()))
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
    np.testing.assert_allclose(restored.bin_edges, table.bin_edges)
    np.testing.assert_allclose(restored.scales, table.scales)

    test_pred = np.array([-1.0, 0.0, 1.5])
    test_spread = np.array([0.4, 0.8, 1.2])
    np.testing.assert_allclose(
        restored.scale(test_pred, test_spread),
        table.scale(test_pred, test_spread),
    )


def test_mondrian_duplicate_and_overlapping_unit_ids_raise() -> None:
    rng = np.random.default_rng(77)
    n_cal = 200
    pred = rng.normal(size=n_cal)
    spread = np.ones(n_cal)
    y = pred + 0.2 * rng.normal(size=n_cal)

    calibrator = MondrianHorizonCalibrator(n_strata=3, alpha=0.10, delta=0.10, min_stratum_size=40)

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

    # Valid fit then overlapping test unit_ids
    calibrator.fit_horizon(1, pred, y, spread, unit_ids=cal_ids)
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
