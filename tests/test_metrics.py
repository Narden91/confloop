"""Property-based and edge-case tests for confloop.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from confloop.contracts import GuardedLabels, LeakageError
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


@given(
    seed=st.integers(min_value=0, max_value=10_000_000),
    n=st.integers(min_value=1, max_value=64),
    alpha=st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def test_winkler_and_pinball_identity_hypothesis(seed: int, n: int, alpha: float) -> None:
    rng = np.random.default_rng(seed)
    y = rng.normal(scale=5.0, size=n)
    lo = rng.normal(scale=5.0, size=n)
    hi = lo + rng.uniform(0.0, 5.0, size=n)

    w = winkler_score(y, lo, hi, alpha)
    assert w.shape == (n,)
    assert np.all(w >= (hi - lo) - 1e-12)

    inside = (y >= lo) & (y <= hi)
    if np.any(inside):
        np.testing.assert_allclose(w[inside], hi[inside] - lo[inside])

    pb_lo = pinball_loss(y, lo, alpha / 2.0)
    pb_hi = pinball_loss(y, hi, 1.0 - alpha / 2.0)
    assert np.all(pb_lo >= 0.0)
    assert np.all(pb_hi >= 0.0)
    reconstructed = (2.0 / alpha) * (pb_lo + pb_hi)
    np.testing.assert_allclose(reconstructed, w, rtol=1e-11, atol=1e-11)


@given(
    seed=st.integers(min_value=0, max_value=10_000_000),
    n=st.integers(min_value=2, max_value=64),
    higher_is_uncertain=st.booleans(),
)
@settings(max_examples=150, deadline=None)
def test_aurc_invariants_hypothesis(seed: int, n: int, higher_is_uncertain: bool) -> None:
    rng = np.random.default_rng(seed)
    risks = rng.uniform(0.0, 10.0, size=n)
    scores = rng.choice(np.array([0.1, 0.5, 0.9, 1.2]), size=n)

    val = aurc(risks, scores, higher_is_uncertain=higher_is_uncertain)
    perm = rng.permutation(n)
    val_perm = aurc(risks[perm], scores[perm], higher_is_uncertain=higher_is_uncertain)
    assert val == pytest.approx(val_perm, rel=1e-12, abs=1e-12)
    assert float(np.min(risks)) - 1e-12 <= val <= float(np.max(risks)) + 1e-12

    const_aurc = aurc(risks, np.ones(n), higher_is_uncertain=higher_is_uncertain)
    assert const_aurc == pytest.approx(float(np.mean(risks)), rel=1e-12, abs=1e-12)


@given(
    seed=st.integers(min_value=0, max_value=10_000_000),
    m=st.integers(min_value=0, max_value=64),
)
@settings(max_examples=150, deadline=None)
def test_holm_bonferroni_invariants_hypothesis(seed: int, m: int) -> None:
    rng = np.random.default_rng(seed)
    pvals = rng.uniform(0.0, 1.0, size=m)
    adj = holm_bonferroni(pvals)
    assert adj.shape == (m,)
    if m > 0:
        assert np.all(adj >= pvals - 1e-15)
        assert np.all((adj >= 0.0) & (adj <= 1.0))
        order = np.argsort(pvals)
        assert np.all(np.diff(adj[order]) >= -1e-15)


@given(
    seed=st.integers(min_value=0, max_value=10_000_000),
    n=st.integers(min_value=4, max_value=64),
)
@settings(max_examples=120, deadline=None)
def test_fdp_fcr_invariants_hypothesis(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    true_good = rng.random(n) < 0.5
    y = rng.normal(size=n)
    lo = y - rng.uniform(0.1, 2.0, size=n)
    hi = y + rng.uniform(0.1, 2.0, size=n)

    empty = fdp_fcr(np.empty(0, dtype=np.intp), true_good, lo, hi, y)
    assert empty == {"fdp": 0.0, "fcr": 0.0, "n_selected": 0.0}

    mask = rng.random(n) < 0.4
    idx = np.flatnonzero(mask)
    res_mask = fdp_fcr(mask, true_good, lo, hi, y)
    res_idx = fdp_fcr(idx, true_good, lo, hi, y)
    assert res_mask == res_idx
    assert 0.0 <= res_mask["fdp"] <= 1.0
    assert 0.0 <= res_mask["fcr"] <= 1.0


def test_moving_block_bootstrap_circular_symmetry_and_validation() -> None:
    # A spike at index 0 is underweighted by non-circular MBB, whereas circular MBB
    # treats all positions symmetrically across rotations.
    x = np.zeros(24, dtype=np.float64)
    x[0] = 24.0
    x_rot = np.roll(x, 7)

    rng1 = np.random.default_rng(2026)
    rng2 = np.random.default_rng(2026)
    m1, lo1, hi1 = moving_block_bootstrap_ci(x, block_len=6, n_boot=4000, rng=rng1, circular=True)
    m2, lo2, hi2 = moving_block_bootstrap_ci(x_rot, block_len=6, n_boot=4000, rng=rng2, circular=True)
    assert m1 == pytest.approx(1.0)
    assert m2 == pytest.approx(1.0)
    # Non-zero shift in circular starts shifts identically modulo 24 -> identical bootstrap distribution
    assert lo1 == pytest.approx(lo2, abs=0.1)
    assert hi1 == pytest.approx(hi2, abs=0.1)

    # Single-element series
    assert moving_block_bootstrap_ci(np.array([3.5]), block_len=1, n_boot=50, circular=True) == (3.5, 3.5, 3.5)

    with pytest.raises(ValueError, match="circular"):
        moving_block_bootstrap_ci(x, block_len=4, circular="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_len"):
        moving_block_bootstrap_ci(x, block_len=True, circular=True)  # type: ignore[arg-type]


def test_worst_group_coverage_and_guarded_labels() -> None:
    cov = GuardedLabels(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1]))
    groups = np.array(["a", "a", "a", "b", "b", "b", "b", "c", "c"])

    res = worst_group_coverage(cov, groups, min_group_size=3)
    assert res["worst_group"] == "b"
    assert res["worst_coverage"] == pytest.approx(0.5)
    assert res["worst_group_size"] == 4
    assert res["overall_coverage"] == pytest.approx(6.0 / 9.0)
    assert res["n_groups"] == 2
    assert res["n_dropped_groups"] == 1
    assert res["group_coverages"] == {"a": pytest.approx(2.0 / 3.0), "b": pytest.approx(0.5)}
    assert res["group_counts"] == {"a": 3, "b": 4}

    # Tuple / object groups
    obj_groups = np.empty(4, dtype=object)
    obj_groups[:] = [(0, 1), (0, 1), (1, 0), (1, 0)]
    res_obj = worst_group_coverage(np.array([True, False, True, True]), obj_groups, min_group_size=2)
    assert res_obj["worst_group"] == (0, 1)
    assert res_obj["worst_coverage"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="min_group_size"):
        worst_group_coverage(cov, groups, min_group_size=10)
    with pytest.raises(ValueError, match="groups"):
        worst_group_coverage(np.array([1, 0]), np.array([0, 1, 2]))
    with pytest.raises(LeakageError):
        worst_group_coverage(np.array([1, 0]), [GuardedLabels(np.array([0])), 1])  # type: ignore[arg-type]


def test_beta_binomial_and_pinball_edges() -> None:
    edge = beta_binomial_coverage_check(np.array([True, True, True]), n_cal=5, alpha=0.05)
    assert edge["expected_coverage"] == 1.0
    assert edge["within_band"] is True

    y_g = GuardedLabels(np.array([1.0, -2.0, 0.5]))
    pred = np.array([0.0, -1.0, 0.5])
    pb = pinball_loss(y_g, pred, tau=0.25)
    np.testing.assert_allclose(pb, np.array([0.25, 0.75, 0.0]))
    assert math.isfinite(float(np.sum(pb)))

    with pytest.raises(ValueError, match="tau"):
        pinball_loss(y_g, pred, tau=1.0)
    with pytest.raises(ValueError, match="matching shapes"):
        pinball_loss(np.array([1.0, 2.0]), np.array([1.0]), tau=0.5)


@pytest.mark.parametrize("circular", [False, True])
@pytest.mark.parametrize(("n", "block_len"), [(48, 12), (53, 12), (25, 1), (25, 25)])
def test_moving_block_bootstrap_prefix_sum_matches_explicit_gather(
    circular: bool,
    n: int,
    block_len: int,
) -> None:
    rng_data = np.random.default_rng(77)
    arr = rng_data.normal(loc=1.5, scale=0.8, size=n)

    mean_fast, lo_fast, hi_fast = moving_block_bootstrap_ci(
        arr, block_len=block_len, n_boot=300, rng=999, alpha=0.05, circular=circular
    )

    gen = np.random.default_rng(999)
    n_starts = n if circular else n - block_len + 1
    n_blocks = math.ceil(n / block_len)
    offsets = np.arange(block_len, dtype=np.intp)
    starts = gen.integers(0, n_starts, size=(300, n_blocks))
    raw_idx = starts[..., None] + offsets
    if circular:
        raw_idx = raw_idx % n
    idx = raw_idx.reshape(300, n_blocks * block_len)[:, :n]
    ref_means = arr[idx].mean(axis=1)
    lo_ref = float(np.quantile(ref_means, 0.025))
    hi_ref = float(np.quantile(ref_means, 0.975))

    assert mean_fast == pytest.approx(float(np.mean(arr)), abs=1e-12)
    assert lo_fast == pytest.approx(lo_ref, abs=1e-12)
    assert hi_fast == pytest.approx(hi_ref, abs=1e-12)


def test_fdp_fcr_and_worst_group_validation() -> None:
    good = np.array([True, False, True, False])
    lo = np.zeros(4)
    hi = np.ones(4)
    y = np.full(4, 0.5)

    with pytest.raises(ValueError, match="unique"):
        fdp_fcr(np.array([1, 1]), good)
    with pytest.raises(ValueError, match="all be provided"):
        fdp_fcr(np.array([0, 2]), good, lower=lo, upper=hi)
    with pytest.raises(ValueError, match="all be provided"):
        fdp_fcr(np.array([0, 2]), good, y_true=y)

    obj_nan = np.empty(3, dtype=object)
    obj_nan[:] = ["a", float("nan"), "a"]
    with pytest.raises(ValueError, match="finite"):
        worst_group_coverage(np.array([1, 1, 0]), obj_nan)
    obj_inf = np.empty(3, dtype=object)
    obj_inf[:] = ["a", math.inf, "a"]
    with pytest.raises(ValueError, match="finite"):
        worst_group_coverage(np.array([1, 1, 0]), obj_inf)
