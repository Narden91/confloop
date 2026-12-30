# Operators Guide

This guide covers the four closed-loop conformal operator modules in `confloop`, their mathematical definitions, and runnable examples.

---

## 1. Batch Conformal Selection (`confloop.selection`)

### Problem
In each closed-loop search or screening round $t$, a surrogate scores a pool of $n$ candidates. You evaluate a random calibration subset $A_t$ of size $m$, test the remaining candidates against a target threshold $\tau$, and want to advance at most $c_t$ (`capacity`) candidates while controlling the conditional False Discovery Rate (FDR) at level $q$.

### Mathematical Definition
1. **Role-randomized split (`split_batch`)**: Draw $A_t \subset \{0, \dots, n-1\}$ uniformly without replacement before observing labels, together with independent tie keys $\eta_i \sim \mathrm{Unif}(0, 1)$. Seen unit IDs are tracked via `seen_units` (and resettable via `reset_seen_units()`).
2. **Directional scores & lexicographic p-values (`lexicographic_pvalues`, `weighted_lexicographic_pvalues`)**:
   - Let $s = -1$ if minimizing (`minimize=True`) or $+1$ if maximizing (`minimize=False`).
   - Calibration scores: $V_i = s \cdot (y_i - \hat{\mu}_i) / \hat{\sigma}_i$ for $i \in A_t$.
   - Test scores: $V_j = s \cdot (\tau - \hat{\mu}_j) / \hat{\sigma}_j$ for $j \notin A_t$.
   - Exact tie-broken split-conformal p-value (computed in $O((m+n)\log(m+n))$ via `np.lexsort`):
     $$p_j = \frac{1 + \sum_{i \in A_t} \mathbf{1}\{(V_i, \eta_i) <_{\mathrm{lex}} (V_j, \eta_j)\}}{m + 1}$$
   - Under covariate shift with likelihood-ratio weights $(w_{\mathrm{cal}}, w_{\mathrm{test}})$, `weighted_lexicographic_pvalues` replaces unit counts with calibration weights.
3. **Benjamini–Hochberg step-up (`bh_select`) & FCR intervals (`bh_fcr_intervals`)**: Produces the discovery set $D_t$ at nominal level $q$, and constructs Benjamini–Yekutieli FCR-adjusted split-conformal intervals on selected units. By default, `dependence="by_harmonic"` divides $q$ by the harmonic number $H_{n_{\mathrm{test}}}$ ($\alpha_{\mathrm{FCR}} = q |S| / (n_{\mathrm{test}} H_{n_{\mathrm{test}}})$) for arbitrary dependence; `dependence="independent_simple"` uses $\alpha_{\mathrm{FCR}} = q |S| / n_{\mathrm{test}}$ under independent test units and a monotone selection rule (with fresh calibration residuals; see Bao et al., 2024, *Biometrika* 111(3):727–742, `arXiv:2301.00584`).
4. **Capacity retention (`uniform_thin`)**:
   - `strategy="thin"` (`C-thin`): If $|D_t| > c_t$, draw $c_t$ indices uniformly without replacement from $D_t$. Preserves conditional FDR $\le q$.
   - `strategy="rank"` (`C-rank`, negative control): Takes the top $c_t$ discoveries by predicted mean. Breaks exchangeability and can violate FDR.
   - `strategy="full"` (`C-full`): Returns all discoveries $D_t$ ignoring capacity.

### Example

```python
import numpy as np
from confloop import BatchConformalSelector, bh_fcr_intervals, weighted_lexicographic_pvalues

rng = np.random.default_rng(123)
n_pool = 80
pred_means = rng.normal(loc=-0.4, scale=1.4, size=n_pool)
pred_scales = np.full(n_pool, 0.3)

selector = BatchConformalSelector(q=0.15, cal_fraction=0.5, rng=rng)
split = selector.split_batch(n_pool=n_pool, unit_ids=[f"cand_{i}" for i in range(n_pool)])

# Observe true labels only for the calibration subset
cal_labels = pred_means[split.cal_index] + rng.normal(scale=0.3, size=split.cal_index.size)

res = selector.select_after_cal(
    split,
    cal_labels=cal_labels,
    pred_means=pred_means,
    pred_scales=pred_scales,
    threshold=0.0,
    capacity=8,
    strategy="thin",
    minimize=True,
)
fresh_res = np.abs(rng.normal(scale=0.3, size=60)) / 0.3
lo_fcr, hi_fcr = bh_fcr_intervals(
    fresh_res, pred_means, pred_scales, res.selected_index, n_test=int(split.test_index.size), q=0.15
)
p_w = weighted_lexicographic_pvalues(
    np.array([0.2, 0.5, 1.1]), np.array([0.4, 0.9]), np.array([1.0, 1.5, 0.8]), np.array([1.0, 1.2]), rng=rng
)
print(f"discoveries={res.discovery_index.size}, selected={res.selected_index.size}, fcr_lo={lo_fcr.shape}, p_w={p_w.round(3).tolist()}")
```

---

## 2. Mondrian Horizon Calibration (`confloop.mondrian`)

### Problem
Multi-step rollouts and multi-regime predictors exhibit heteroscedastic errors across prediction levels and horizons, while individual steps inside an episode are correlated.

### Mathematical Definition
- **Unit/episode isolation**: Pass one calibration summary per independent episode with unique `unit_ids`. Duplicate IDs within a split or overlap between calibration, validation, and test splits raise `ValueError`.
- **Standardized combined uncertainty**: When two spread signals $(u_1, u_2)$ are available, scales $(s_1, s_2)$ are fitted as positive medians strictly on calibration/validation data:
  $$u_{\mathrm{raw}} = \sqrt{(u_1 / s_1)^2 + (u_2 / s_2)^2}$$
- **Mondrian strata**: Calibration points are partitioned into `n_strata` bins (falling back to `fallback_strata` when sample size is below `n_strata * min_stratum_size`). Within each stratum $g$, normalized residuals are calibrated independently: symmetric $r_i = |\hat{y}_i - y_i| / \max(u_i, \text{spread\_floor})$ by default, or asymmetric signed tails $r_{\mathrm{signed}, i} = (y_i - \hat{y}_i) / \max(u_i, \text{spread\_floor})$ at level $\alpha/2$ when `signed_residuals=True` (requires `alpha < 0.5`; sets `scales_lower`, `scales_upper`, `MondrianTable.scale_bounds`). Pass separate `val_pred_returns` and `val_raw_spreads` (or `val_u1`, `val_u2`) so bin edges and floors are not fitted on $D_{\mathrm{cal}}$.
- **PAC Beta-Binomial quantile (`pac_beta_binomial_quantile`)**: With union bound $\delta_g = \delta / G$ (or $\delta / (2G)$ per tail when `signed_residuals=True`), uses $O(\log m)$ binary search over `scipy.special.betainc` to return the smallest order statistic $r_{(j)}$ certifying training-conditional coverage $\ge 1 - \alpha$ with probability $\ge 1 - \delta_g$, or $+\infty$ if the stratum is too small.
- **Full calibrator serialization**: Both `MondrianTable.to_dict()` / `from_dict()` (`schema_version=1`) and `MondrianHorizonCalibrator.to_dict(include_unit_ids=...)` / `from_dict()` round-trip calibrated state cleanly through JSON.

### Example

```python
import json
import numpy as np
from confloop import MondrianHorizonCalibrator

rng = np.random.default_rng(5)
n_val, n_cal, n_test = 160, 400, 80

cal = MondrianHorizonCalibrator(n_strata=4, alpha=0.10, delta=0.10, min_stratum_size=40)
pred_val = rng.normal(size=n_val)
u1_val = rng.uniform(0.4, 1.2, size=n_val)
u2_val = rng.uniform(0.1, 0.5, size=n_val)
pred_cal = rng.normal(size=n_cal)
u1_cal = rng.uniform(0.4, 1.2, size=n_cal)
u2_cal = rng.uniform(0.1, 0.5, size=n_cal)
y_cal = pred_cal + np.hypot(u1_cal, u2_cal) * (rng.exponential(scale=0.6, size=n_cal) - 0.3)

table = cal.fit_horizon(
    horizon=5,
    pred_returns=pred_cal,
    target_returns=y_cal,
    u1=u1_cal,
    u2=u2_cal,
    unit_ids=[f"cal_{i}" for i in range(n_cal)],
    val_pred_returns=pred_val,
    val_u1=u1_val,
    val_u2=u2_val,
    val_unit_ids=[f"val_{i}" for i in range(n_val)],
    signed_residuals=True,
)

# Round-trip JSON serialization preserves multi-horizon calibrator state
restored_cal = MondrianHorizonCalibrator.from_dict(json.loads(json.dumps(cal.to_dict(include_unit_ids=True))))

pred_test = rng.normal(size=n_test)
spread_test = restored_cal.combine_uncertainty(
    rng.uniform(0.4, 1.2, size=n_test),
    rng.uniform(0.1, 0.5, size=n_test),
    horizon=5,
)
lo, hi = restored_cal.predict_interval(5, pred_test, spread_test, unit_ids=[f"test_{i}" for i in range(n_test)])
lo_w, hi_w = restored_cal.get_table(5).scale_bounds(pred_test, spread_test)
assert np.allclose(pred_test - lo, lo_w) and np.allclose(hi - pred_test, hi_w)
print(f"horizon={table.horizon}, asymmetric={table.asymmetric}, mean_width={(hi - lo).mean():.3f}")
```

---

## 3. Delayed-Feedback Tracking (`confloop.tracking`)

### Problem
In time-series forecasting and streaming control, error variance shifts periodically (e.g., diurnal or weekly cycles) and the true label for origin $t_j$ is only observed after horizon delay $H$.

### Core Components
- **`DelayBlockTracker` (`Phase-ACI+`)**:
  1. `fit_scale`: Fits shrunk, floored geometric phase scales $\hat{s}_b$ on `D_fit` across granularities (`flat`, `phase_coarse`, `phase`, `phase_wkday`, or chronological `"auto"` selection by Winkler loss).
  2. `calibrate`: Computes initial normalized split quantile $\tilde{q}_0$ on a strictly later `D_q` slice (`fit_timestamps[-1] < cal_timestamps[0]`). Supports exact `int64` nanosecond precision for `np.datetime64[ns]` timestamps and `np.timedelta64` horizons.
  3. `track` (offline) or `step` + `update` (online): Updates an unclipped normalized tracker $\tilde{q}_j \in \mathbb{R}$ only once origin $t_i + H \le t_j$:
     $$\tilde{q} \leftarrow \tilde{q} + \gamma \left(\mathbf{1}\{e_i / \hat{s}_{b(t_i)} > \tilde{q}_i\} - \alpha\right), \quad \gamma = \frac{\eta_{\mathrm{blk}}}{K} \max(\tilde{q}_0, \varepsilon_\gamma)$$
     with delay count $K = \max(1, \lceil H / \Delta t_{\min} \rceil)$ and non-negative returned half-width $q_j = \hat{s}_{b(t_j)} \max(0, \tilde{q}_j)$. Online queues support bounded `max_pending` FIFO eviction, `expire_before(cutoff_timestamp)`, and tolerance matching via `timestamp_tol` (with dual non-lookahead checks).
- **`CalSelectPlus`**: Chronologically selects both calendar granularity and pooling window (`full` vs `recent`) via Winkler loss without test lookahead; `n_folds > 1` averages Winkler loss across expanding chronological folds.
- **`MatchedClockControls`**: Fits zero-parameter calendar baselines (`coarse`, `T`, `week_phase_2T`) to separate genuine adaptive tracking gains from calendar periodicity.
- **`weighted_conformal_quantile`**: Exact weighted split-conformal quantile following Barber et al. (2023) with `test_weight=1.0` by default, vectorized in bounded memory chunks for 1D cells and returning $+\infty$ when weight mass below `1 - alpha` cannot be met (unless `cap_at_max=True`).

### Example (Online Causal Loop + `datetime64[ns]` + Matched Controls)

```python
import numpy as np
from confloop import CalSelectPlus, DelayBlockTracker, MatchedClockControls, weighted_conformal_quantile

rng = np.random.default_rng(19)
n = 600
ts = np.datetime64("2026-06-01T00:00:00", "ns") + np.arange(n, dtype="timedelta64[h]").astype("timedelta64[ns]")
phases = np.arange(n) % 24
scales = 0.3 + 2.0 * np.sin(2.0 * np.pi * phases / 24.0) ** 2
residuals = np.abs(rng.normal(scale=scales))

# 1. Online causal tracking with timedelta64(6, "h") delay and bounded queue
tracker = DelayBlockTracker(alpha=0.10, period=24, eta_blk=0.30, max_pending=24)
tracker.fit_scale(residuals[:300], phases[:300], fit_timestamps=ts[:300])
tracker.calibrate(residuals[300:420], phases[300:420], cal_timestamps=ts[300:420])
tracker.reset_online(dt_min=np.timedelta64(1, "h"))

horizon = np.timedelta64(6, "h")
emitted = []
for idx in range(420, 460):
    emitted.append(tracker.step(timestamp=ts[idx], phase=int(phases[idx])))
    if idx - 6 >= 420:
        origin_i = idx - 6
        tracker.update(
            origin_timestamp=ts[origin_i],
            observed_score=float(residuals[origin_i]),
            horizon=horizon,
            current_timestamp=ts[idx],
        )

# 2. Zero-parameter clock baselines and multi-fold chronological selector
controls = MatchedClockControls.fit_all(residuals[:420], phases[:420], alpha=0.10, period=24)
selector = CalSelectPlus(alpha=0.10, period=24).fit(residuals[:420], phases[:420], timestamps=ts[:420], n_folds=3)

# 3. Weighted conformal quantile under exponential decay weights
weights = 0.98 ** np.arange(100, 0, -1)
q_w = weighted_conformal_quantile(residuals[320:420], weights, alpha=0.10)

print(
    f"online_steps={len(emitted)}, selected={selector.selected_method_}, "
    f"clock_T_hw={controls['T'].half_widths(phases[420:424]).mean():.3f}, q_w={q_w:.3f}"
)
```

---

## 4. Shift Detection and Deferral (`confloop.cascade`)

### Problem
Autonomous predictors need both an anytime-valid distribution-shift alarm and a metrology-compliant decision rule near physical or safety tolerance bounds.

### Core Components
- **`online_conformal_pvalue`**: Computes Vovk's smoothed online conformal p-value from past nonconformity scores `(s_1, ..., s_{t-1})` and current score `s_t`. Under exchangeability, these p-values are i.i.d. `Unif(0, 1)`, meeting the conditional super-uniformity hypothesis required by `BettingCUSUM`.
- **`BettingCUSUM`**: Maintains non-negative conformal e-process states across one or more betting exponents `kappa` (`float | Sequence[float]`):
  - `mode="mixture"` (default): $M_{t,k} = (R_{t-1,k} + \pi_t) e_{t,k} + \frac{1}{t+1}$ with $\pi_t = \frac{1}{t(t+1)}$ and $e_{t,k} = (1 - \lambda) + \lambda \kappa_k \max(p_t, p_{\mathrm{floor}})^{\kappa_k - 1}$. Averaging $M_t = \frac{1}{K}\sum_k M_{t,k}$ preserves Ville's inequality $\mathbb{P}_{H_0}(\exists t : M_t \ge 1/\alpha) \le \alpha$.
  - `mode="page_cusum"`: $M_{t,k} = \max(1, M_{t-1,k}) e_{t,k}$ for sequential change-point ARL $\ge 1/\alpha$ control.
  - Supports vectorized batch updates via `update_batch(p_values)` and JSON checkpointing via `state_dict()` and `load_state_dict()`.
  - **Do not** feed p-values computed against a fixed split-conformal calibration set into `BettingCUSUM`: shared calibration-set dependence breaks conditional super-uniformity and inflates false-alarm rates above $\alpha$.
- **`GuardBandDeferral`**: Evaluates intervals $[L, U]$ against tolerance limits $[T_L, T_U]$ per JCGM 101/106:
  - `accept` if $L \ge T_L + w_{\mathrm{guard}}$ and $U \le T_U - w_{\mathrm{guard}}$ (and `TUR >= min_tur` when `min_tur` is set).
  - `reject` if $U < T_L$ or $L > T_U$ (subject to `min_tur`).
  - `defer` if the interval enters a guard band, straddles $T_L$ or $T_U$, or fails `min_tur`.
  - `decide_batch(lowers, uppers, u_ai=...)` vectorizes evaluation across 1D arrays; `decide_from_samples` uses `ddof=1` with zero $1/\sqrt{T}$ shrinkage; `welch_satterthwaite_df(u_components, nu_components)` computes effective GUM degrees of freedom.
- **`ConformalCascadeGate`**: Combines `BettingCUSUM`, optional residual violation streaks (`confirm_windows`), backup out-of-scope check (`tau_oos`), and `GuardBandDeferral` to route every step to `"fast"`, `"backup"`, or `"slow"`. All inputs are validated before updating streak or `BettingCUSUM` state.

### Example

```python
import numpy as np
from confloop import BettingCUSUM, ConformalCascadeGate, GuardBandDeferral, online_conformal_pvalue
from confloop.cascade import welch_satterthwaite_df

rng = np.random.default_rng(13)
past_scores = rng.exponential(scale=1.0, size=30)
p_online = online_conformal_pvalue(past_scores, current_score=1.0, rng=rng)
nu_eff = welch_satterthwaite_df([0.04, 0.03], [12.0, np.inf])
guard = GuardBandDeferral(
    tolerance_low=-2.0,
    tolerance_high=2.0,
    u_ref=0.05,
    propagate_u_ref=True,
    ref_coverage_factor=1.96,
    min_tur=4.0,
    w_guard=0.10,
)
samples = np.array([0.1, 0.4, -0.2, 0.3, 0.0, 0.5])
sample_decision = guard.decide_from_samples(samples, q_cal=2.0)
batch_decisions = guard.decide_batch(np.array([-0.8, 1.5]), np.array([0.9, 2.3]), u_ai=0.35)

cusum = BettingCUSUM(alpha=0.05, kappa=(0.25, 0.5, 0.75), mode="mixture")
router = ConformalCascadeGate(
    cusum=cusum,
    guard_band=guard,
    confirm_windows=2,
    tau_oos=0.8,
)

step_fast = router.route(p_value=p_online, interval=(-0.8, 0.9), u_ai=0.35)
step_defer = router.route(p_value=0.4, interval=(1.5, 2.3), u_ai=0.35)

print(
    f"p={p_online:.3f}, nu_eff={nu_eff:.1f}, sample={sample_decision.decision} (TUR={sample_decision.tur:.2f}), "
    f"batch={batch_decisions['decisions'].tolist()}, fast={step_fast.tier}/{step_fast.reason}, "
    f"defer={step_defer.tier}/{step_defer.reason}"
)
```
