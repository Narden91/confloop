<div align="center">

# confloop

**Closed-loop conformal prediction in pure NumPy and SciPy.**

[![CI](https://img.shields.io/github/actions/workflow/status/Narden91/confloop/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/Narden91/confloop/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Core](https://img.shields.io/badge/core-NumPy%20%2B%20SciPy-013243?style=flat-square&logo=numpy&logoColor=white)](pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-mypy%20strict%20%7C%20PEP%20561-2A6DB2?style=flat-square)](pyproject.toml)
[![Code Style](https://img.shields.io/badge/code%20style-ruff-D7FF64?style=flat-square&logo=ruff&logoColor=111111)](https://docs.astral.sh/ruff/)
[![PyPI](https://img.shields.io/pypi/v/confloop?style=flat-square&color=0D9488&label=PyPI)](https://pypi.org/project/confloop/)
[![Concept DOI](https://img.shields.io/badge/Concept%20DOI-10.5281%2Fzenodo.25715827-007EC6?style=flat-square)](https://doi.org/10.5281/zenodo.25715827)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](LICENSE)

[Installation](#installation) • [Quickstart](#quickstart) • [Operators](#operators-at-a-glance) • [Examples](#usage-examples) • [Adapters](#optional-adapters) • [Validity](#validity-boundaries) • [Docs](#documentation) • [API](#public-api) • [Citation](#citation)

</div>

---

Standard split-conformal prediction assumes passive, exchangeable data. Closed-loop systems break that assumption through candidate selection, correlated rollouts, delayed labels, and distribution shift.

`confloop` provides strictly typed statistical operators for closed-loop uncertainty quantification in pure Python on top of `numpy>=1.26` and `scipy>=1.13`, with zero deep-learning or simulator dependencies in the core package.

```mermaid
flowchart LR
    A["Predictions & Pool / Stream"] --> B["selection.py (C-thin BH, FCR)"]
    A --> C["mondrian.py (PAC Strata, CQR)"]
    A --> D["tracking.py (Delayed Phase-ACI+)"]
    B --> E["cascade.py (BettingCUSUM + JCGM 106)"]
    C --> E
    D --> E
    E --> F["Decisions: Select / Accept / Backup / Defer"]
    F -. "contracts.py (Disjoint Units, Causal Time, Isolated RNG)" .-> G["metrics.py (Read-Only Diagnostics)"]
    H["adapters/ (Lazy: ribs, botorch, sklearn, torch)"] -.-> B
    H -.-> C
    H -.-> E
```

## Key Properties

- **Minimal core footprint**: pure `NumPy` + `SciPy`, `py.typed` (PEP 561), `mypy --strict`, zero heavy core imports (`torch`, `scikit-learn`, `botorch`, `ribs`, `mujoco`, `pandas`, `matplotlib`).
- **Explicit statistical contracts**: finite-sample FDR selection & FCR intervals, $O(\log m)$ PAC Beta-Binomial calibration (symmetric and asymmetric signed residuals), anytime-valid e-process alarms, delayed periodic quantile tracking with `datetime64[ns]` precision, and JCGM 101/106 guard-band deferral.
- **Built-in anti-leakage checks (`confloop.contracts`)**: rejects duplicate or overlapping unit IDs, blocks lookahead timestamps (`1 ns` exact `int64` resolution), recursively blocks `GuardedLabels` inside nested containers, and keeps diagnostic RNG streams isolated from control state.
- **Lazy ecosystem adapters (`confloop.adapters`)**: optional wrappers for `pyribs`, `BoTorch`, `scikit-learn`, and `PyTorch` that never load third-party libraries unless explicitly called.

> [!IMPORTANT]
> `confloop` separates calibration guarantees by assumption class. Read [Validity Boundaries](#validity-boundaries) before picking an operator for production or benchmark runs.

## Installation

Install the core package (`numpy>=1.26`, `scipy>=1.13` only):

```bash
pip install confloop
```

Or install from source:

```bash
pip install git+https://github.com/Narden91/confloop.git
```

Install optional ecosystem extras only when using `confloop.adapters`:

```bash
pip install "confloop[qd]"     # pyribs quality-diversity adapter
pip install "confloop[bo]"     # BoTorch / GPyTorch / PyTorch Bayesian optimization adapter
pip install "confloop[sk]"     # scikit-learn regressor adapter
pip install "confloop[torch]"  # PyTorch ensemble & Mondrian tensor helpers
```

For local development with tests, property checks, linting, and strict type checking:

```bash
git clone https://github.com/Narden91/confloop.git
cd confloop
pip install -e ".[dev]"
```

Using `uv`:

```bash
uv pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from confloop import BatchConformalSelector, GuardBandDeferral, IsolatedRNGStreams

streams = IsolatedRNGStreams.from_seed(42)
rng = streams.calibrator

# 1. Closed-loop conformal batch selection with exact C-thin capacity control
selector = BatchConformalSelector(q=0.2, cal_fraction=0.5, rng=rng)
pred_means = rng.normal(loc=-0.5, scale=1.5, size=60)
split = selector.split_batch(n_pool=60, cal_size=30)
cal_labels = pred_means[split.cal_index] + rng.normal(scale=0.25, size=30)
res = selector.select_after_cal(
    split,
    cal_labels=cal_labels,
    pred_means=pred_means,
    pred_scales=np.full(60, 0.25),
    threshold=0.0,
    capacity=6,
    strategy="thin",
)

# 2. JCGM 101/106 conformity deferral without 1/sqrt(T) shrinkage
guard = GuardBandDeferral(
    tolerance_low=-1.0, tolerance_high=1.0, u_ref=0.05, min_tur=4.0, w_guard=0.05
)
decision = guard.decide(lower=-0.4, upper=0.6, u_ai=0.25)

print(f"selected={res.selected_index.tolist()}, decision={decision.decision}, TUR={decision.tur:.1f}")
```

## Operators at a Glance

| Operator | Module | Problem Addressed | Core Method |
| :--- | :--- | :--- | :--- |
| `BatchConformalSelector`, `weighted_lexicographic_pvalues`, `bh_fcr_intervals` | `confloop.selection` | Candidate selection under batch capacity & selective intervals | Role-randomized split, $O((m+n)\log(m+n))$ `lexsort` p-values, BH selection, `C-thin` thinning, BY FCR intervals |
| `MondrianHorizonCalibrator`, `pac_beta_binomial_quantile` | `confloop.mondrian` | Correlated multi-step rollouts and heteroscedastic regimes | Unit-isolated Mondrian strata, $O(\log m)$ `betainc` PAC quantiles, symmetric/asymmetric CQR, versioned JSON `to_dict`/`from_dict` |
| `DelayBlockTracker` | `confloop.tracking` | Periodic series with delayed feedback `K` | Unclipped `Phase-ACI+`, exact `datetime64[ns]` `int64` timestamps, bounded `max_pending` & `expire_before`, `timestamp_tol` |
| `CalSelectPlus`, `MatchedClockControls`, `weighted_conformal_quantile` | `confloop.tracking` | Calendar granularity selection & weighted quantiles | Multi-fold chronological Winkler selection, zero-parameter clock baselines, chunk-vectorized weighted conformal quantile |
| `BettingCUSUM`, `online_conformal_pvalue`, `GuardBandDeferral`, `ConformalCascadeGate` | `confloop.cascade` | Online shift detection and conformity routing | Smoothed online p-values, multi-`kappa` / `page_cusum` e-processes (`update_batch`, `state_dict`), JCGM 101/106 `w_guard`, `decide_batch`, `welch_satterthwaite_df` |
| Anti-leakage & RNG contracts | `confloop.contracts` | Data leakage, lookahead, and RNG cross-talk | `GuardedLabels`, recursive `reject_guarded`, `check_disjoint_units`, `check_chronological_timestamps`, `IsolatedRNGStreams` |
| Diagnostic Metrics | `confloop.metrics` | Statistical evaluation of closed-loop runs | Beta-Binomial check, Winkler score, pinball loss, worst-group coverage, FDP/FCR, AURC, circular MBB CI, Holm–Bonferroni |

## Usage Examples

### 1. Batch Selection & Selective FCR Intervals

```python
import numpy as np
from confloop import BatchConformalSelector, bh_fcr_intervals, weighted_lexicographic_pvalues

rng = np.random.default_rng(123)
pred_means = rng.normal(loc=-0.4, scale=1.4, size=80)
pred_scales = np.full(80, 0.3)

selector = BatchConformalSelector(q=0.15, cal_fraction=0.5, rng=rng)
split = selector.split_batch(n_pool=80, unit_ids=[f"cand_{i}" for i in range(80)])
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
print(f"selected={res.selected_index.size}, fcr_shape={lo_fcr.shape}, p_w={p_w.round(3).tolist()}")
```

### 2. Episode-Isolated Mondrian PAC Calibration (Asymmetric + JSON)

```python
import json
import numpy as np
from confloop import MondrianHorizonCalibrator, pac_beta_binomial_quantile

rng = np.random.default_rng(7)
n_val, n_cal, n_test = 160, 240, 120

cal = MondrianHorizonCalibrator(n_strata=4, alpha=0.10, delta=0.10, min_stratum_size=40)
pred_val = rng.normal(size=n_val)
spread_val = rng.uniform(0.5, 1.5, size=n_val)
pred_cal = rng.normal(size=n_cal)
spread_cal = rng.uniform(0.5, 1.5, size=n_cal)
y_cal = pred_cal + spread_cal * (rng.exponential(scale=0.7, size=n_cal) - 0.35)

table = cal.fit_horizon(
    horizon=1,
    pred_returns=pred_cal,
    target_returns=y_cal,
    raw_spreads=spread_cal,
    val_pred_returns=pred_val,
    val_raw_spreads=spread_val,
    unit_ids=[f"ep_cal_{i}" for i in range(n_cal)],
    val_unit_ids=[f"ep_val_{i}" for i in range(n_val)],
    signed_residuals=True,
)
restored = MondrianHorizonCalibrator.from_dict(json.loads(json.dumps(cal.to_dict(include_unit_ids=True))))

pred_test = rng.normal(size=n_test)
spread_test = rng.uniform(0.5, 1.5, size=n_test)
y_test = pred_test + spread_test * (rng.exponential(scale=0.7, size=n_test) - 0.35)
test_ids = [f"ep_test_{i}" for i in range(n_test)]

lo, hi = restored.predict_interval(1, pred_test, spread_test, unit_ids=test_ids)
per_stratum = restored.stratum_coverage(1, pred_test, y_test, spread_test, unit_ids=test_ids)
q_pac = pac_beta_binomial_quantile(np.abs(y_cal - pred_cal), alpha=0.10, delta=0.05)

print(f"strata={table.num_strata}, asym={table.asymmetric}, min_cov={min(per_stratum.values()):.3f}, q_pac={q_pac:.3f}")
```

### 3. Delayed-Feedback Periodic Tracking (`Phase-ACI+` & `datetime64[ns]`)

```python
import numpy as np
from confloop import CalSelectPlus, DelayBlockTracker

rng = np.random.default_rng(11)
n = 960
ts = np.datetime64("2026-06-01T00:00:00", "ns") + np.arange(n, dtype="timedelta64[h]").astype("timedelta64[ns]")
phases = np.arange(n) % 24
scale = 0.25 + 2.5 * np.sin(2.0 * np.pi * phases / 24.0) ** 2
residuals = np.abs(rng.normal(scale=scale))

tracker = DelayBlockTracker(alpha=0.10, period=24, eta_blk=0.30, max_pending=48)
tracker.fit_scale(residuals[:480], phases[:480], fit_timestamps=ts[:480])
tracker.calibrate(residuals[480:720], phases[480:720], cal_timestamps=ts[480:720])

half_widths, diag = tracker.track(
    residuals[720:], phases[720:], origins=ts[720:], horizon=np.timedelta64(24, "h")
)
cv_sel = CalSelectPlus(alpha=0.10, period=24).fit(residuals[:720], phases[:720], timestamps=ts[:720], n_folds=3)
print(
    f"granularity={diag['selected_granularity']}, cv={cv_sel.selected_method_}, "
    f"cov={diag['interval_cov']:.3f}, mean_hw={half_widths.mean():.3f}"
)
```

### 4. Shift Detection and Three-Tier Conformity Routing

```python
import numpy as np
from confloop import BettingCUSUM, ConformalCascadeGate, GuardBandDeferral, online_conformal_pvalue
from confloop.cascade import welch_satterthwaite_df

rng = np.random.default_rng(7)
past_scores = rng.exponential(scale=1.0, size=30)
p_online = online_conformal_pvalue(past_scores, current_score=1.1, rng=rng)
cusum = BettingCUSUM(alpha=0.05, kappa=(0.25, 0.5, 0.75), mode="mixture")
guard = GuardBandDeferral(
    tolerance_low=0.0, tolerance_high=10.0, u_ref=0.1, min_tur=4.0, w_guard=0.15
)
router = ConformalCascadeGate(cusum=cusum, guard_band=guard, confirm_windows=2)

out_ok = router.route(p_value=p_online, interval=(2.0, 4.0), u_ai=0.5)
out_defer = router.route(p_value=0.40, interval=(9.2, 10.6), u_ai=0.5)
batch = guard.decide_batch(np.array([2.0, 9.2]), np.array([4.0, 10.6]), u_ai=0.5)
nu_eff = welch_satterthwaite_df([0.06, 0.08], [10.0, np.inf])

print(
    f"p={p_online:.3f} | {out_ok.tier}/{out_ok.reason} | {out_defer.tier}/{out_defer.reason} | "
    f"batch={batch['decisions'].tolist()} | nu_eff={nu_eff:.1f}"
)
```

### 5. Evaluation Metrics & Anti-Leakage Contracts

```python
import numpy as np
from confloop import GuardedLabels
from confloop.metrics import (
    aurc,
    beta_binomial_coverage_check,
    holm_bonferroni,
    moving_block_bootstrap_ci,
    pinball_loss,
    winkler_score,
    worst_group_coverage,
)

rng = np.random.default_rng(3)
y_hat = rng.normal(size=200)
spread = rng.uniform(0.6, 1.4, size=200)
y = GuardedLabels(y_hat + spread * rng.normal(size=200), tag="held_out_eval")
lo, hi = y_hat - 1.65 * spread, y_hat + 1.65 * spread
covered = (y.reveal_for_metrics() >= lo) & (y.reveal_for_metrics() <= hi)
groups = np.where(y_hat >= 0.0, "high", "low")

bb = beta_binomial_coverage_check(covered, n_cal=200, alpha=0.10)
scores = winkler_score(y, lo, hi, alpha=0.10)
pb = pinball_loss(y, hi, tau=0.95)
wg = worst_group_coverage(covered, groups, min_group_size=20)
mean_w, ci_lo, ci_hi = moving_block_bootstrap_ci(scores, block_len=16, n_boot=500, rng=rng, circular=True)
risk_area = aurc(risks=(~covered).astype(float), scores=hi - lo)
adj_p = holm_bonferroni([0.01, 0.04, 0.20])

print(
    f"within_band={bb['within_band']}, worst_grp={wg['worst_coverage']:.3f}, "
    f"winkler={mean_w:.2f} [{ci_lo:.2f}, {ci_hi:.2f}], pinball={pb.mean():.3f}, "
    f"aurc={risk_area:.4f}, p_adj={adj_p.round(3).tolist()}"
)
```

## Optional Adapters

`confloop.adapters` provides four lazy integration wrappers matching the extras in [`pyproject.toml`](pyproject.toml). Importing `confloop` or `confloop.adapters` never imports any external ML or simulation library; optional packages are loaded only when an adapter method or helper is called:

| Extra | Module | Entry Points | Purpose |
| :--- | :--- | :--- | :--- |
| `confloop[qd]` | `confloop.adapters.ribs` | `ConformalRibsSelector` | Unit-isolated `BatchConformalSelector` wrapper for `pyribs` `Scheduler.ask()` / `tell()` loops (`tell_mode="archive" \| "full_tell"`) |
| `confloop[bo]` | `confloop.adapters.botorch` | `BoTorchConformalSelector`, `botorch_posterior_select` | Detaches `BoTorch` posterior mean/variance tensors to 1D NumPy for `C-thin` selection |
| `confloop[sk]` | `confloop.adapters.sklearn` | `ConformalSklearnRegressor` | Pairs scikit-learn regressors with `MondrianHorizonCalibrator` (3-way spread split, `.predict()`, `get_params()` / `set_params()`) and optional `GuardBandDeferral` |
| `confloop[torch]` | `confloop.adapters.torch` | `torch_ensemble_guard`, `torch_mondrian_intervals` | Evaluates vectorized JCGM 101/106 ensemble guards (without $1/\sqrt{T}$ shrinkage) and device/dtype-preserving Mondrian intervals (including `bfloat16`) |

## Validity Boundaries

| Operator / Function | Guarantee Class | Required Assumptions & Scope |
| :--- | :--- | :--- |
| `BatchConformalSelector` (`strategy="thin"`) | Finite-sample exact | Conditional FDR `<= q` given past rounds under exchangeable batch scores; uniform thinning keeps validity when discoveries exceed capacity. |
| `weighted_lexicographic_pvalues` | Finite-sample weighted | Super-uniform conformal p-values under exact likelihood-ratio weights (`sum(weights_cal) > 0`). |
| `bh_fcr_intervals` | Selective FCR | Benjamini–Yekutieli FCR `<= q` (`dependence="by_harmonic"` default under arbitrary dependence; `"independent_simple"` under independent units & monotone selection) with fresh `cal_residuals` (see also Bao et al., 2024, *Biometrika*). |
| `BatchConformalSelector` (`strategy="rank"`) | Negative control (invalid) | Ranking discoveries by predicted score breaks exchangeability when capacity binds and can exceed `q`. |
| `pac_beta_binomial_quantile` & `MondrianHorizonCalibrator` | Finite-sample PAC | Training-conditional coverage `>= 1 - alpha` with probability `>= 1 - delta` on independent calibration units (pass separate `val_*` splits to avoid calibration-fitted edges/floor); returns `+inf` if a stratum cannot certify `(alpha, delta)`. |
| `weighted_conformal_quantile` | Finite-sample weighted | Weighted split-conformal coverage bound with `test_weight=1.0` default and exact total-variation shift term (Barber et al., 2023). |
| `BettingCUSUM` & `online_conformal_pvalue` | Anytime-valid e-process / ARL | `mode="mixture"` satisfies Ville's inequality (`P(exists t: M_t >= 1/alpha) <= alpha`) for sequentially super-uniform online p-values (`online_conformal_pvalue`); do not feed fixed split-CP p-values. |
| `DelayBlockTracker` (`Phase-ACI+`) | Shift-tolerant asymptotic | Tracks nonstationary periodic series under feedback delay `K`, targeting `O(1 / N_eff)` coverage error rather than finite-sample exactness. |
| `GuardBandDeferral` | Metrology rule (JCGM 101/106) | Classifies intervals against `[T_L, T_U]` with `w_guard` without `1/sqrt(T)` or `1/sqrt(n_cal)` shrinkage; TUR assumes valid `u_ai` and `u_ref`. |

## Public API

Top-level imports from `confloop`:

- **Classes**: `BatchConformalSelector`, `BettingCUSUM`, `MondrianHorizonCalibrator`, `DelayBlockTracker`, `CalSelectPlus`, `MatchedClockControls`, `GuardBandDeferral`, `ConformalCascadeGate`
- **Contracts**: `GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`
- **Functions**: `bh_select`, `uniform_thin`, `weighted_lexicographic_pvalues`, `bh_fcr_intervals`, `online_conformal_pvalue`, `pac_beta_binomial_quantile`, `weighted_conformal_quantile`
- **Metadata**: `__version__` (`"0.5.1"`)

Additional submodule exports:

- `confloop.contracts`: `GuardedLabels`, `IsolatedRNGStreams`, `LeakageError`, `check_chronological_timestamps`, `check_disjoint_units`, `reject_guarded`
- `confloop.selection`: `lexicographic_pvalues`, `weighted_lexicographic_pvalues`, `bh_fcr_intervals`, `BatchSplit`, `SelectionResult`
- `confloop.mondrian`: `MondrianTable`
- `confloop.tracking`: `MatchedClockControls`
- `confloop.cascade`: `online_conformal_pvalue`, `BettingCUSUM`, `GuardDecision`, `CascadeDecision`, `welch_satterthwaite_df`
- `confloop.metrics`: `beta_binomial_coverage_check`, `winkler_score`, `pinball_loss`, `fdp_fcr`, `worst_group_coverage`, `aurc`, `moving_block_bootstrap_ci`, `holm_bonferroni`
- `confloop.adapters`: `ribs`, `botorch`, `sklearn`, `torch` (lazy submodules)

## Documentation

Detailed guides and architecture notes live in [`docs/`](docs/index.md):

- [Documentation Home](docs/index.md) — Closed-loop failure modes and operator selection table.
- [Architecture](docs/architecture.md) — Package layout, module dependency graph, immutability, lazy adapters, and isolation checks.
- [Operators Guide](docs/operators.md) — Mathematical definitions and runnable examples for `selection`, `mondrian`, `tracking`, and `cascade`.
- [Validity Boundaries](docs/validity.md) — Guarantee tiers, required assumptions, negative controls, and JCGM 101/106 rules.
- [Metrics & Anti-Leakage Contracts](docs/metrics-and-contracts.md) — Read-only diagnostic functions and runtime leakage guards.
- [API Reference](docs/api-reference.md) — Full public signatures, dataclasses, and exceptions.
- [Contributing](CONTRIBUTING.md) — Local setup, quality gates, core LOC budget, and optional adapter testing.

## Development

Run the local quality suite from the repository root (see [CONTRIBUTING.md](CONTRIBUTING.md) for full contributor guidelines):

```bash
ruff check .
mypy --strict src/confloop
pytest -W error -rs --cov=confloop --cov-fail-under=90
```

The test suite covers Hypothesis property checks across all modules (`C-thin` vs `C-rank` negative control, invariants in `mondrian`, `tracking`, `cascade`, and `metrics`), 1,000-draw Monte Carlo checks for `pac_beta_binomial_quantile`, `datetime64[ns]` 1-ns precision and bounded queues under delayed periodic shifts, online vs. fixed split-CP checks for `BettingCUSUM`, adversarial numerical edge cases, mock and real-dependency adapter tests (enforced with zero skips in the Linux `adapters-real-deps` CI job), anti-leakage checks, and subprocess import isolation blocking heavy optional dependencies.

## References

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*.
- Benjamini, Y., & Yekutieli, D. (2005). False discovery rate–adjusted multiple confidence intervals for selected parameters. *Journal of the American Statistical Association*.
- Bao, Y., Huo, Y., Ren, H., & Zou, C. (2024). Selective conformal inference with false coverage-statement rate control. *Biometrika*, 111(3), 727–742 (`arXiv:2301.00584`).
- Jin, Y., & Candès, E. J. (2023). Selection by prediction with conformal p-values. *Journal of Machine Learning Research*.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *Asian Conference on Machine Learning (ACML)*.
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics*.
- Gibbs, I., & Candès, E. J. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems (NeurIPS)*.
- Vovk, V., & Wang, R. (2021). E-values: Calibration, combination and applications. *The Annals of Statistics*.
- JCGM 101:2008. *Evaluation of measurement data — Propagation of distributions using a Monte Carlo method*. BIPM.
- JCGM 106:2012. *Evaluation of measurement data — The role of measurement uncertainty in conformity assessment*. BIPM.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*.
- Politis, D. N., & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. *Exploring the Limits of Bootstrap*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.

## Citation

Citation metadata lives in [`CITATION.cff`](CITATION.cff):

- **Concept DOI** (`10.5281/zenodo.25715827`): cites `confloop` across all versions and resolves to the latest release.
- **Version `0.5.0` DOI** (`10.5281/zenodo.25715828`): cites the archived `0.5.0` release.

```bibtex
@software{nardone2026confloop,
  author  = {Nardone, Emanuele},
  title   = {confloop: Closed-Loop Conformal Prediction in Python},
  version = {0.5.1},
  year    = {2026},
  license = {MIT},
  doi     = {10.5281/zenodo.25715827},
  url     = {https://github.com/Narden91/confloop}
}
```

## License

Released under the [MIT License](LICENSE).
