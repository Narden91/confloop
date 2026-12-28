"""Black-box acceptance and unit tests for confloop.selection."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from confloop import BatchConformalSelector, bh_select, uniform_thin
from confloop.metrics import fdp_fcr
from confloop.selection import lexicographic_pvalues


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
