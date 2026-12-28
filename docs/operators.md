# Operators Guide

This guide covers the four closed-loop conformal operator modules in `confloop`, their mathematical definitions, and runnable examples.

---

## 1. Batch Conformal Selection (`confloop.selection`)

### Problem
In each closed-loop search or screening round $t$, a surrogate scores a pool of $n$ candidates. You evaluate a random calibration subset $A_t$ of size $m$, test the remaining candidates against a target threshold $\tau$, and want to advance at most $c_t$ (`capacity`) candidates while controlling the conditional False Discovery Rate (FDR) at level $q$.

### Mathematical Definition
1. **Role-randomized split (`split_batch`)**: Draw $A_t \subset \{0, \dots, n-1\}$ uniformly without replacement before observing labels, together with independent tie keys $\eta_i \sim \mathrm{Unif}(0, 1)$.
2. **Directional scores & lexicographic p-values (`lexicographic_pvalues`)**:
   - Let $s = -1$ if minimizing (`minimize=True`) or $+1$ if maximizing (`minimize=False`).
   - Calibration scores: $V_i = s \cdot (y_i - \hat{\mu}_i) / \hat{\sigma}_i$ for $i \in A_t$.
   - Test scores: $V_j = s \cdot (\tau - \hat{\mu}_j) / \hat{\sigma}_j$ for $j \notin A_t$.
   - Exact tie-broken split-conformal p-value:
     $$p_j = \frac{1 + \sum_{i \in A_t} \mathbf{1}\{(V_i, \eta_i) <_{\mathrm{lex}} (V_j, \eta_j)\}}{m + 1}$$
3. **Benjamini–Hochberg step-up (`bh_select`)**: Produces the discovery set $D_t$ at nominal level $q$.
4. **Capacity retention (`uniform_thin`)**:
   - `strategy="thin"` (`C-thin`): If $|D_t| > c_t$, draw $c_t$ indices uniformly without replacement from $D_t$. Preserves conditional FDR $\le q$.
   - `strategy="rank"` (`C-rank`, negative control): Takes the top $c_t$ discoveries by predicted mean. Breaks exchangeability and can violate FDR.
   - `strategy="full"` (`C-full`): Returns all discoveries $D_t$ ignoring capacity.

### Example

```python
import numpy as np
from confloop import BatchConformalSelector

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
print(f"discoveries={res.discovery_index.size}, selected={res.selected_index.size}")
```

---

## 2. Mondrian Horizon Calibration (`confloop.mondrian`)

### Problem
Multi-step rollouts and multi-regime predictors exhibit heteroscedastic errors across prediction levels and horizons, while individual steps inside an episode are correlated.

### Mathematical Definition
- **Unit/episode isolation**: Pass one calibration summary per independent episode with unique `unit_ids`. Duplicate IDs within a split or overlap between calibration, validation, and test splits raise `ValueError`.
- **Standardized combined uncertainty**: When two spread signals $(u_1, u_2)$ are available, scales $(s_1, s_2)$ are fitted as positive medians strictly on calibration/validation data:
  $$u_{\mathrm{raw}} = \sqrt{(u_1 / s_1)^2 + (u_2 / s_2)^2}$$
- **Mondrian strata**: Calibration points are partitioned into `n_strata` bins (falling back to `fallback_strata` when sample size is below `n_strata * min_stratum_size`). Within each stratum $g$, normalized residuals $r_i = |\hat{y}_i - y_i| / \max(u_i, \text{spread\_floor})$ are calibrated independently.
- **PAC Beta-Binomial quantile (`pac_beta_binomial_quantile`)**: With union bound $\delta_g = \delta / G$, returns the smallest order statistic $r_{(j)}$ whose Binomial CDF at $1 - \alpha$ reaches $1 - \delta_g$, certifying training-conditional coverage $\ge 1 - \alpha$ with probability $\ge 1 - \delta_g$. Returns $+\infty$ if the stratum is too small to certify $(\alpha, \delta_g)$.

### Example

```python
import json
import numpy as np
from confloop import MondrianHorizonCalibrator
from confloop.mondrian import MondrianTable

rng = np.random.default_rng(5)
n_cal, n_test = 240, 80

cal = MondrianHorizonCalibrator(n_strata=4, alpha=0.10, delta=0.10, min_stratum_size=40)
pred_cal = rng.normal(size=n_cal)
u1_cal = rng.uniform(0.4, 1.2, size=n_cal)
u2_cal = rng.uniform(0.1, 0.5, size=n_cal)
y_cal = pred_cal + np.hypot(u1_cal, u2_cal) * rng.normal(scale=0.6, size=n_cal)

table = cal.fit_horizon(
    horizon=5,
    pred_returns=pred_cal,
    target_returns=y_cal,
    u1=u1_cal,
    u2=u2_cal,
    unit_ids=[f"cal_{i}" for i in range(n_cal)],
)

# Round-trip JSON serialization preserves table state exactly
restored = MondrianTable.from_dict(json.loads(json.dumps(table.to_dict())))

pred_test = rng.normal(size=n_test)
spread_test = cal.combine_uncertainty(
    rng.uniform(0.4, 1.2, size=n_test),
    rng.uniform(0.1, 0.5, size=n_test),
    horizon=5,
)
lo, hi = cal.predict_interval(5, pred_test, spread_test, unit_ids=[f"test_{i}" for i in range(n_test)])
assert np.allclose(hi - pred_test, restored.scale(pred_test, spread_test))
print(f"horizon={table.horizon}, strata={table.num_strata}, mean_width={(hi - lo).mean():.3f}")
```

---

## 3. Delayed-Feedback Tracking (`confloop.tracking`)

### Problem
In time-series forecasting and streaming control, error variance shifts periodically (e.g., diurnal or weekly cycles) and the true label for origin $t_j$ is only observed after horizon delay $H$.

### Core Components
- **`DelayBlockTracker` (`Phase-ACI+`)**:
  1. `fit_scale`: Fits shrunk, floored geometric phase scales $\hat{s}_b$ on `D_fit` across granularities (`flat`, `phase_coarse`, `phase`, `phase_wkday`, or chronological `"auto"` selection by Winkler loss).
  2. `calibrate`: Computes initial normalized split quantile $\tilde{q}_0$ on a strictly later `D_q` slice (`fit_timestamps[-1] < cal_timestamps[0]`).
  3. `track` (offline) or `step` + `update` (online): Updates an unclipped normalized tracker $\tilde{q}_j \in \mathbb{R}$ only once origin $t_i + H \le t_j$:
     $$\tilde{q} \leftarrow \tilde{q} + \gamma \left(\mathbf{1}\{e_i / \hat{s}_{b(t_i)} > \tilde{q}_i\} - \alpha\right), \quad \gamma = \frac{\eta_{\mathrm{blk}}}{K} \max(\tilde{q}_0, \varepsilon_\gamma)$$
     with delay count $K = \max(1, \lceil H / \Delta t_{\min} \rceil)$ and non-negative returned half-width $q_j = \hat{s}_{b(t_j)} \max(0, \tilde{q}_j)$.
- **`CalSelectPlus`**: Chronologically selects both calendar granularity and pooling window (`full` vs `recent`) via Winkler loss without test lookahead.
- **`MatchedClockControls`**: Fits zero-parameter calendar baselines (`coarse`, `T`, `week_phase_2T`) to separate genuine adaptive tracking gains from calendar periodicity.
- **`weighted_conformal_quantile`**: Exact weighted split-conformal quantile following Barber et al. (2023), returning $+\infty$ when weight mass below `1 - alpha` cannot be met (unless `cap_at_max=True`).

### Example (Online Causal Loop + Matched Controls)

```python
import numpy as np
from confloop import CalSelectPlus, DelayBlockTracker, weighted_conformal_quantile
from confloop.tracking import MatchedClockControls

rng = np.random.default_rng(19)
n = 600
ts = np.arange(n, dtype=np.float64)
phases = np.arange(n) % 24
scales = 0.3 + 2.0 * np.sin(2.0 * np.pi * phases / 24.0) ** 2
residuals = np.abs(rng.normal(scale=scales))

# 1. Online causal tracking with delay H = 6
tracker = DelayBlockTracker(alpha=0.10, period=24, eta_blk=0.30)
tracker.fit_scale(residuals[:300], phases[:300], fit_timestamps=ts[:300])
tracker.calibrate(residuals[300:420], phases[300:420], cal_timestamps=ts[300:420])

horizon = 6
emitted = []
for idx in range(420, 460):
    emitted.append(tracker.step(timestamp=ts[idx], phase=int(phases[idx])))
    if idx - horizon >= 420:
        origin_i = idx - horizon
        tracker.update(
            origin_timestamp=ts[origin_i],
            observed_score=float(residuals[origin_i]),
            horizon=horizon,
            current_timestamp=ts[idx],
        )

# 2. Zero-parameter clock baselines and chronological selector
controls = MatchedClockControls.fit_all(residuals[:420], phases[:420], alpha=0.10, period=24)
selector = CalSelectPlus(alpha=0.10, period=24).fit(residuals[:420], phases[:420], timestamps=ts[:420])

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
- **`BettingCUSUM`**: Maintains a non-negative conformal e-process martingale $M_t = R_t + B_t$ starting at $M_0 = 1$, with reserve allocation $\pi_t = \frac{1}{t(t+1)}$ and power-law betting factor:
  $$e_t = (1 - \lambda) + \lambda \kappa \max(p_t, p_{\mathrm{floor}})^{\kappa - 1}$$
  Alarms when $M_t \ge 1/\alpha$. By Ville's inequality, null false-alarm probability stays $\le \alpha$ across arbitrary stopping times.
- **`GuardBandDeferral`**: Evaluates a prediction interval $[L, U]$ against tolerance limits $[T_L, T_U]$ per JCGM 101/106:
  - `accept` if $L \ge T_L$ and $U \le T_U$ (and `TUR >= min_tur` when `min_tur` is set).
  - `reject` if $U < T_L$ or $L > T_U$ (subject to `min_tur`).
  - `defer` if the interval straddles $T_L$ or $T_U$, or if $\mathrm{TUR} = u_{\mathrm{AI}} / u_{\mathrm{ref}} < \text{min\_tur}$.
  - `decide_from_samples` computes sample standard deviation with `ddof=1` and strictly avoids dividing by $\sqrt{T}$ or $\sqrt{n_{\mathrm{cal}}}$.
  - When `propagate_u_ref=True`, widens half-widths in quadrature with `ref_coverage_factor * u_ref`.
- **`ConformalCascadeGate`**: Combines `BettingCUSUM`, optional residual violation streaks (`confirm_windows`), backup out-of-scope check (`tau_oos`), and `GuardBandDeferral` to route every step to `"fast"`, `"backup"`, or `"slow"`.

### Example

```python
import numpy as np
from confloop import ConformalCascadeGate, GuardBandDeferral
from confloop.cascade import BettingCUSUM

guard = GuardBandDeferral(
    tolerance_low=-2.0,
    tolerance_high=2.0,
    u_ref=0.05,
    propagate_u_ref=True,
    min_tur=4.0,
)
# Build interval directly from ensemble samples (ddof=1, no 1/sqrt(T) shrinkage)
samples = np.array([0.1, 0.4, -0.2, 0.3, 0.0, 0.5])
sample_decision = guard.decide_from_samples(samples, q_cal=2.0)

cusum = BettingCUSUM(alpha=0.05, kappa=0.5)
router = ConformalCascadeGate(
    cusum=cusum,
    guard_band=guard,
    confirm_windows=2,
    tau_oos=0.8,
)

step_fast = router.route(p_value=0.5, interval=(-0.8, 0.9), u_ai=0.35)
step_defer = router.route(p_value=0.4, interval=(1.5, 2.3), u_ai=0.35)

print(
    f"sample={sample_decision.decision} (TUR={sample_decision.tur:.2f}), "
    f"fast={step_fast.tier}/{step_fast.reason}, defer={step_defer.tier}/{step_defer.reason}"
)
```
