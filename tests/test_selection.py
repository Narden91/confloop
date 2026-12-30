"""Black-box acceptance and unit tests for confloop.selection."""

from __future__ import annotations

from bisect import bisect_left

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from confloop import BatchConformalSelector, bh_select, uniform_thin
from confloop.contracts import GuardedLabels, LeakageError
from confloop.metrics import fdp_fcr
from confloop.selection import (
    bh_fcr_intervals,
    lexicographic_pvalues,
    weighted_lexicographic_pvalues,
)


def test_lexicographic_pvalues_exact_and_tie_broken() -> None:
    scores_cal = np.array([1.0, 2.0, 2.0, 4.0])
    scores_test = np.array([0.5, 2.0, 2.0, 5.0])
    tie_cal = np.array([0.1, 0.2, 0.8, 0.3])
    tie_test = np.array([0.5, 0.55, 0.9, 0.4])

    pvals = lexicographic_pvalues(
        scores_cal,
        scores_test,
        tie_keys_cal=tie_cal,
        tie_keys_test=tie_test,
    )
    # cal pairs: (1.0, 0.1), (2.0, 0.2), (2.0, 0.8), (4.0, 0.3)
    # test pairs:
    # (0.5, 0.5): 0 cal smaller -> 1/5
    # (2.0, 0.5): 2 cal smaller -> 3/5
    # (2.0, 0.9): 3 cal smaller -> 4/5
    # (5.0, 0.4): 4 cal smaller -> 5/5
    np.testing.assert_allclose(pvals, np.array([1 / 5, 3 / 5, 4 / 5, 5 / 5]))

    empty_p = lexicographic_pvalues(scores_cal, np.empty(0), rng=7)
    assert empty_p.shape == (0,)

    with pytest.raises(ValueError, match=r"tie|collision|unique|duplicate"):
        lexicographic_pvalues(
            np.array([1.0, 1.0]),
            np.array([1.0]),
            tie_keys_cal=np.array([0.5, 0.9]),
            tie_keys_test=np.array([0.5]),
        )


def test_bh_select_step_up_and_validation() -> None:
    pvals = np.array([0.25, 0.01, 0.04, 0.03, 0.50])
    # Sorted: 0.01 (<=0.02), 0.03 (<=0.04), 0.04 (<=0.06), 0.25 (>0.08), 0.50
    selected = bh_select(pvals, q=0.10)
    assert selected.dtype == np.intp
    np.testing.assert_array_equal(selected, np.array([1, 2, 3], dtype=np.intp))

    none_selected = bh_select(np.array([0.2, 0.4, 0.8]), q=0.10)
    assert none_selected.size == 0

    with pytest.raises(ValueError, match="q"):
        bh_select(pvals, q=0.0)


def test_uniform_thin_capacity_and_hypergeometric_uniformity() -> None:
    disc = np.array([9, 2, 5, 1, 7], dtype=np.intp)
    np.testing.assert_array_equal(uniform_thin(disc, capacity=5, rng=0), np.array([1, 2, 5, 7, 9]))
    assert uniform_thin(disc, capacity=0, rng=0).size == 0

    rng = np.random.default_rng(123)
    counts = np.zeros(10, dtype=np.int64)
    n_draws = 1000
    for _ in range(n_draws):
        kept = uniform_thin(disc, capacity=2, rng=rng)
        assert kept.size == 2
        assert np.all(np.diff(kept) > 0)
        assert set(kept.tolist()).issubset(set(disc.tolist()))
        counts[kept] += 1

    # Each element in disc has exact inclusion probability 2/5 = 0.4
    freqs = counts[disc] / n_draws
    assert np.all((freqs >= 0.32) & (freqs <= 0.48))


def test_batch_conformal_selector_minimize_and_maximize() -> None:
    rng = np.random.default_rng(42)
    selector = BatchConformalSelector(q=0.2, cal_fraction=0.5, rng=rng)
    split = selector.split_batch(20, unit_ids=[f"u{i}" for i in range(20)])
    assert split.cal_index.size == 10
    assert split.test_index.size == 10
    assert np.intersect1d(split.cal_index, split.test_index).size == 0

    with pytest.raises(ValueError, match="unit"):
        selector.split_batch(4, unit_ids=["a", "a", "b", "c"])

    y_all = np.linspace(-2.0, 2.0, 20)
    mu_all = y_all + 0.05
    scales = np.ones(20)

    res_min = selector.select_after_cal(
        split,
        cal_labels=y_all[split.cal_index],
        pred_means=mu_all,
        pred_scales=scales,
        threshold=0.0,
        capacity=3,
        strategy="thin",
        minimize=True,
    )
    assert res_min.selected_index.size <= 3
    assert set(res_min.selected_index.tolist()).issubset(set(res_min.discovery_index.tolist()))
    assert set(res_min.discovery_index.tolist()).issubset(set(split.test_index.tolist()))

    res_max = selector.select_after_cal(
        split,
        cal_labels=-y_all[split.cal_index],
        pred_means=-mu_all,
        pred_scales=scales,
        threshold=0.0,
        capacity=3,
        strategy="full",
        minimize=False,
    )
    np.testing.assert_array_equal(res_max.selected_index, res_max.discovery_index)


def test_c_thin_exchangeable_batches_hypothesis_and_conditional_fdr() -> None:
    """Verify C-thin maintains marginal and conditional FDR <= q_t over 500 exchangeable batches."""
    q_t = 0.20
    records: list[tuple[float, bool, bool]] = []

    @given(
        seed=st.integers(min_value=0, max_value=10_000_000),
        n_pool=st.integers(min_value=24, max_value=48),
        theta=st.sampled_from([0.0, 0.5]),
        capacity=st.integers(min_value=1, max_value=4),
        cal_fraction=st.sampled_from([0.4, 0.5]),
    )
    @settings(max_examples=500, deadline=None)
    def _property(
        seed: int,
        n_pool: int,
        theta: float,
        capacity: int,
        cal_fraction: float,
    ) -> None:
        rng = np.random.default_rng(seed)
        # Generate an exchangeable batch with ~50% true-good (Y < 0) and ~50% nulls (Y >= 0).
        is_good = rng.random(n_pool) < 0.50
        y = np.where(is_good, -1.5 + 0.3 * rng.standard_normal(n_pool), 0.5 + 0.5 * rng.standard_normal(n_pool))
        # Ensure label sign matches ground-truth good definition cleanly after noise.
        true_good = y < 0.0
        mu = y + 0.25 * rng.standard_normal(n_pool)
        scales = 0.5 + rng.random(n_pool)

        # Inject duplicate tie fraction theta (e.g. theta = 0.5) preserving exchangeability.
        n_ties = round(theta * n_pool)
        if n_ties >= 2:
            tie_slots = rng.choice(n_pool, size=n_ties, replace=False)
            n_good_ties = n_ties // 2
            y[tie_slots[:n_good_ties]] = -1.0
            y[tie_slots[n_good_ties:]] = 0.5
            true_good[tie_slots[:n_good_ties]] = True
            true_good[tie_slots[n_good_ties:]] = False
            mu[tie_slots] = -1.0
            scales[tie_slots] = 1.0

        selector = BatchConformalSelector(q=q_t, cal_fraction=cal_fraction, rng=rng)
        split = selector.split_batch(n_pool)
        res = selector.select_after_cal(
            split,
            cal_labels=y[split.cal_index],
            pred_means=mu,
            pred_scales=scales,
            threshold=0.0,
            capacity=capacity,
            strategy="thin",
            minimize=True,
        )

        assert res.selected_index.size <= capacity
        assert np.all(np.diff(res.selected_index) > 0)
        assert set(res.selected_index.tolist()).issubset(set(res.discovery_index.tolist()))
        assert set(res.discovery_index.tolist()).issubset(set(split.test_index.tolist()))
        assert np.all((res.pvalues > 0.0) & (res.pvalues <= 1.0))

        metrics_res = fdp_fcr(res.selected_index, true_good)
        records.append((metrics_res["fdp"], theta == 0.5, res.discovery_index.size > capacity))

    _property()

    assert len(records) == 500
    fdps = np.array([r[0] for r in records], dtype=np.float64)
    has_ties = np.array([r[1] for r in records], dtype=bool)
    cap_bound = np.array([r[2] for r in records], dtype=bool)

    assert np.sum(has_ties) >= 100
    assert np.sum(cap_bound) >= 100
    assert float(np.mean(fdps)) <= q_t
    assert float(np.mean(fdps[has_ties])) <= q_t
    assert float(np.mean(fdps[cap_bound])) <= q_t


def test_c_thin_conditional_fdr_fixed_pool_with_ties_and_capacity() -> None:
    """Conditioned on fixed multiset G_t with theta=0.5 ties and |D_t| > c_t, E[FDP | G_t] <= q_t."""
    q_t = 0.20
    n_pool = 60
    y = np.empty(n_pool, dtype=np.float64)
    mu = np.empty(n_pool, dtype=np.float64)
    scales = np.ones(n_pool, dtype=np.float64)

    # 30 tied items (theta = 0.5): 20 true good, 10 null, all sharing identical (mu, scale)
    y[:20] = -1.2
    y[20:30] = 0.5
    mu[:30] = -1.0

    # 30 distinct items: 20 true good, 10 null
    rng_init = np.random.default_rng(99)
    y[30:50] = -1.5 - rng_init.uniform(0.0, 0.5, size=20)
    mu[30:50] = y[30:50] + 0.1
    y[50:60] = 0.8 + rng_init.uniform(0.0, 0.5, size=10)
    mu[50:60] = y[50:60] + 0.1
    true_good = y < 0.0

    rng = np.random.default_rng(2026)
    selector = BatchConformalSelector(q=q_t, cal_fraction=0.5, rng=rng)
    fdps: list[float] = []
    cap_bound_count = 0
    for _ in range(400):
        split = selector.split_batch(n_pool)
        res = selector.select_after_cal(
            split,
            cal_labels=y[split.cal_index],
            pred_means=mu,
            pred_scales=scales,
            threshold=0.0,
            capacity=4,
            strategy="thin",
            minimize=True,
        )
        if res.discovery_index.size > 4:
            cap_bound_count += 1
        fdps.append(fdp_fcr(res.selected_index, true_good)["fdp"])

    assert cap_bound_count == 400
    assert float(np.mean(fdps)) <= q_t


def test_c_rank_violates_fdr_while_c_thin_controls_fdr() -> None:
    """Negative control: C-rank breaks FDR > q_t under capacity binding while C-thin stays <= q_t."""
    q_t = 0.20
    n_pool = 100
    capacity = 3

    # 60 easy true-good, 6 deceptive nulls (very low pred_mean but Y >= 0), 34 plain nulls
    y = np.concatenate([np.full(60, -1.0), np.full(6, 2.0), np.full(34, 1.0)])
    mu = np.concatenate([np.full(60, -1.0), np.full(6, -5.0), np.full(34, 1.0)])
    scales = np.ones(n_pool, dtype=np.float64)
    true_good = y < 0.0

    rng = np.random.default_rng(777)
    selector = BatchConformalSelector(q=q_t, cal_fraction=0.5, rng=rng)

    thin_fdps: list[float] = []
    rank_fdps: list[float] = []
    for _ in range(300):
        split = selector.split_batch(n_pool)
        res = selector.select_after_cal(
            split,
            cal_labels=y[split.cal_index],
            pred_means=mu,
            pred_scales=scales,
            threshold=0.0,
            capacity=capacity,
            strategy="thin",
            minimize=True,
        )
        thin_fdps.append(fdp_fcr(res.selected_index, true_good)["fdp"])
        rank_fdps.append(fdp_fcr(res.rank_selected_index, true_good)["fdp"])

    assert float(np.mean(thin_fdps)) <= q_t
    assert float(np.mean(rank_fdps)) > 2.0 * q_t


def _reference_lexicographic_pvalues(
    cal: np.ndarray,
    test: np.ndarray,
    eta_cal: np.ndarray,
    eta_test: np.ndarray,
) -> np.ndarray:
    sorted_cal = sorted(zip(cal.tolist(), eta_cal.tolist(), strict=True))
    counts = [1 + bisect_left(sorted_cal, (s, k)) for s, k in zip(test.tolist(), eta_test.tolist(), strict=True)]
    return np.asarray(counts, dtype=np.float64) / float(cal.size + 1)


@given(
    seed=st.integers(min_value=0, max_value=10_000_000),
    m=st.integers(min_value=1, max_value=64),
    n=st.integers(min_value=0, max_value=64),
    theta=st.sampled_from([0.0, 0.5, 1.0]),
)
@settings(max_examples=200, deadline=None)
def test_lexicographic_pvalues_bit_parity_with_reference(
    seed: int,
    m: int,
    n: int,
    theta: float,
) -> None:
    rng = np.random.default_rng(seed)
    cal = rng.normal(size=m)
    test = rng.normal(size=n)
    if theta == 1.0:
        cal.fill(0.0)
        test.fill(0.0)
    elif theta == 0.5:
        cal[rng.random(m) < 0.5] = 0.0
        if n > 0:
            test[rng.random(n) < 0.5] = 0.0

    eta = rng.random(m + n)
    while np.unique(eta).size != m + n:
        eta = rng.random(m + n)
    eta_cal, eta_test = eta[:m], eta[m:]

    cal.setflags(write=False)
    test.setflags(write=False)
    eta_cal.setflags(write=False)
    eta_test.setflags(write=False)

    actual = lexicographic_pvalues(cal, test, tie_keys_cal=eta_cal, tie_keys_test=eta_test)
    expected = _reference_lexicographic_pvalues(cal, test, eta_cal, eta_test)
    assert np.array_equal(actual, expected)


def test_batch_selector_seen_units_and_reset() -> None:
    sel = BatchConformalSelector(q=0.2, cal_fraction=0.5, rng=12)
    assert sel.seen_units == frozenset()

    sel.split_batch(4, unit_ids=["u0", "u1", "u2", "u3"])
    assert sel.seen_units == frozenset({"u0", "u1", "u2", "u3"})
    assert isinstance(sel.seen_units, frozenset)

    with pytest.raises(ValueError, match="Overlapping unit IDs"):
        sel.split_batch(4, unit_ids=["u3", "u4", "u5", "u6"])

    sel.reset_seen_units()
    assert sel.seen_units == frozenset()
    sp = sel.split_batch(4, unit_ids=["u3", "u4", "u5", "u6"])
    assert sp.unit_ids == ("u3", "u4", "u5", "u6")


def test_weighted_lexicographic_pvalues_exact_edges_and_superuniformity() -> None:
    cal = np.array([1.0, 2.0, 2.0, 4.0])
    test = np.array([0.5, 2.0, 5.0])
    w_cal = np.array([1.0, 2.0, 3.0, 4.0])
    w_test = np.array([2.0, 1.0, 0.5])
    tie_cal = np.array([0.1, 0.2, 0.8, 0.3])
    tie_test = np.array([0.5, 0.55, 0.4])

    pvals = weighted_lexicographic_pvalues(
        cal, test, w_cal, w_test, tie_keys_cal=tie_cal, tie_keys_test=tie_test
    )
    # total w_cal = 10.0
    # test 0 (0.5, 0.5): 0 preceding -> (2 + 0) / (2 + 10) = 2/12
    # test 1 (2.0, 0.55): cal[0], cal[1] precede -> (1 + 1 + 2) / (1 + 10) = 4/11
    # test 2 (5.0, 0.4): all 4 precede -> (0.5 + 10) / (0.5 + 10) = 1.0
    np.testing.assert_allclose(pvals, np.array([2.0 / 12.0, 4.0 / 11.0, 1.0]))

    # Unit weights match unweighted lexicographic_pvalues
    np.testing.assert_allclose(
        weighted_lexicographic_pvalues(
            cal, test, np.ones_like(cal), np.ones_like(test), tie_keys_cal=tie_cal, tie_keys_test=tie_test
        ),
        lexicographic_pvalues(cal, test, tie_keys_cal=tie_cal, tie_keys_test=tie_test),
    )

    empty = weighted_lexicographic_pvalues(cal, np.empty(0), w_cal, np.empty(0), rng=0)
    assert empty.shape == (0,)

    # Validation checks
    with pytest.raises(ValueError, match="strictly positive sum"):
        weighted_lexicographic_pvalues(cal, test, np.zeros_like(cal), w_test, rng=0)
    with pytest.raises(ValueError, match="non-negative"):
        weighted_lexicographic_pvalues(cal, test, np.array([1.0, -0.1, 1.0, 1.0]), w_test, rng=0)
    with pytest.raises(ValueError, match="weights_test"):
        weighted_lexicographic_pvalues(cal, test, w_cal, np.array([1.0]), rng=0)
    with pytest.raises(LeakageError):
        weighted_lexicographic_pvalues(cal, test, GuardedLabels(w_cal), w_test, rng=0)

    # Super-uniformity under covariate shift with exact likelihood-ratio weights dQ/dP
    rng = np.random.default_rng(31415)
    m_cal = 200
    n_trials = 600
    u_grid = np.array([0.05, 0.10, 0.20, 0.50])
    collected: list[float] = []
    for _ in range(n_trials):
        x_cal = rng.normal(0.0, 1.0, size=m_cal)
        x_test = rng.normal(0.8, 1.0, size=1)
        # Likelihood ratio w(x) = exp(0.8 * x - 0.32) for N(0.8, 1) / N(0, 1)
        wc = np.exp(0.8 * x_cal - 0.32)
        wt = np.exp(0.8 * x_test - 0.32)
        # Null scores share conditional distribution V | X ~ N(X, 1)
        v_cal = x_cal + rng.normal(size=m_cal)
        v_test = x_test + rng.normal(size=1)
        pv = weighted_lexicographic_pvalues(v_cal, v_test, wc, wt, rng=rng)
        collected.append(float(pv[0]))
    pv_arr = np.asarray(collected)
    for u in u_grid:
        assert float(np.mean(pv_arr <= u)) <= u + 0.04


def test_bh_fcr_intervals_fcr_control_and_validation() -> None:
    cal_res = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    means = np.array([1.0, 2.0, 3.0, 4.0])
    scales = np.array([1.0, 2.0, 0.5, 1.5])

    lo_empty, hi_empty = bh_fcr_intervals(cal_res, means, scales, np.empty(0, dtype=np.intp), n_test=4, q=0.2)
    assert lo_empty.shape == (0,)
    assert hi_empty.shape == (0,)

    # Inf quantile when m is too small for adjusted level
    lo_inf, hi_inf = bh_fcr_intervals(np.array([0.5, 1.0]), means, scales, np.array([1]), n_test=10, q=0.2)
    assert np.all(lo_inf == -np.inf)
    assert np.all(hi_inf == np.inf)

    # Exact finite quantile check (independent_simple): sel=2, n_test=4, q=0.2 -> alpha_fcr=0.1, m=10 -> ceil(11*0.9)=10 -> q=1.0
    lo_fin, hi_fin = bh_fcr_intervals(
        cal_res, means, scales, np.array([1, 2]), n_test=4, q=0.2, dependence="independent_simple"
    )
    np.testing.assert_allclose(lo_fin, np.array([2.0 - 2.0, 3.0 - 0.5]))
    np.testing.assert_allclose(hi_fin, np.array([2.0 + 2.0, 3.0 + 0.5]))

    # Default dependence="by_harmonic" divides q by H_4 = 25/12 -> alpha_fcr = 0.048 -> ceil(11*0.952)=11 > 10 -> inf
    lo_by, hi_by = bh_fcr_intervals(cal_res, means, scales, np.array([1, 2]), n_test=4, q=0.2)
    lo_by_exp, hi_by_exp = bh_fcr_intervals(
        cal_res, means, scales, np.array([1, 2]), n_test=4, q=0.2, dependence="by_harmonic"
    )
    assert np.array_equal(lo_by, lo_by_exp)
    assert np.array_equal(hi_by, hi_by_exp)
    assert np.all(lo_by == -np.inf)
    assert np.all(hi_by == np.inf)

    # Finite comparison: both finite at m=45, by_harmonic gives strictly wider intervals than independent_simple
    cal_45 = np.linspace(0.1, 4.5, 45)
    lo_h, hi_h = bh_fcr_intervals(cal_45, means, scales, np.array([1, 2]), n_test=4, q=0.2, dependence="by_harmonic")
    lo_i, hi_i = bh_fcr_intervals(
        cal_45, means, scales, np.array([1, 2]), n_test=4, q=0.2, dependence="independent_simple"
    )
    assert np.all(np.isfinite(lo_h))
    assert np.all(np.isfinite(hi_h))
    assert np.all((hi_h - lo_h) > (hi_i - lo_i))

    with pytest.raises(ValueError, match="dependence"):
        bh_fcr_intervals(cal_res, means, scales, np.array([1]), n_test=4, q=0.2, dependence="bad")  # type: ignore[arg-type]

    # Edge: alpha_fcr == 1.0 under independent_simple -> k == 0 -> zero width
    lo_zero, hi_zero = bh_fcr_intervals(
        cal_res, means, scales, np.array([0, 1]), n_test=2, q=1.0, dependence="independent_simple"
    )
    np.testing.assert_allclose(lo_zero, means[[0, 1]])
    np.testing.assert_allclose(hi_zero, means[[0, 1]])

    # Validation checks
    with pytest.raises(ValueError, match="unique"):
        bh_fcr_intervals(cal_res, means, scales, np.array([1, 1]), n_test=4, q=0.2)
    with pytest.raises(ValueError, match="non-bool"):
        bh_fcr_intervals(cal_res, means, scales, np.array([True, False]), n_test=4, q=0.2)
    with pytest.raises(ValueError, match="n_test"):
        bh_fcr_intervals(cal_res, means, scales, np.array([0, 1]), n_test=1, q=0.2)
    with pytest.raises(ValueError, match="strictly positive"):
        bh_fcr_intervals(cal_res, means, np.array([1.0, 0.0, 1.0, 1.0]), np.array([0]), n_test=4, q=0.2)
    with pytest.raises(LeakageError):
        bh_fcr_intervals(GuardedLabels(cal_res), means, scales, np.array([0]), n_test=4, q=0.2)

    # Empirical FCR <= q simulation (Bao et al., 2024 / BY 2005) using independent calibration split
    rng = np.random.default_rng(9876)
    q = 0.20
    fcrs_by: list[float] = []
    fcrs_indep: list[float] = []
    for _ in range(300):
        n_pool = 40
        is_good = rng.random(n_pool) < 0.5
        y = np.where(is_good, -1.2 + 0.4 * rng.normal(size=n_pool), 0.6 + 0.4 * rng.normal(size=n_pool))
        mu = y + 0.3 * rng.normal(size=n_pool)
        sc = np.full(n_pool, 0.3)

        sel_tool = BatchConformalSelector(q=q, cal_fraction=0.5, rng=rng)
        sp = sel_tool.split_batch(n_pool)
        res = sel_tool.select_after_cal(
            sp,
            cal_labels=y[sp.cal_index],
            pred_means=mu,
            pred_scales=sc,
            threshold=0.0,
            strategy="full",
            minimize=True,
        )
        # Independent fresh calibration residuals for FCR interval construction
        y_fresh = rng.normal(size=60)
        mu_fresh = y_fresh + 0.3 * rng.normal(size=60)
        fresh_res = np.abs(y_fresh - mu_fresh) / 0.3
        lo_by_s, hi_by_s = bh_fcr_intervals(
            fresh_res, mu, sc, res.selected_index, n_test=int(sp.test_index.size), q=q
        )
        lo_in_s, hi_in_s = bh_fcr_intervals(
            fresh_res,
            mu,
            sc,
            res.selected_index,
            n_test=int(sp.test_index.size),
            q=q,
            dependence="independent_simple",
        )
        if res.selected_index.size == 0:
            fcrs_by.append(0.0)
            fcrs_indep.append(0.0)
        else:
            y_sel = y[res.selected_index]
            fcrs_by.append(float(np.mean((y_sel < lo_by_s) | (y_sel > hi_by_s))))
            fcrs_indep.append(float(np.mean((y_sel < lo_in_s) | (y_sel > hi_in_s))))

    assert float(np.mean(fcrs_by)) <= q
    assert float(np.mean(fcrs_indep)) <= q

