<div align="center">

# confloop

**Closed-loop conformal prediction in pure NumPy and SciPy.**

[![CI](https://img.shields.io/github/actions/workflow/status/Narden91/confloop/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/Narden91/confloop/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Core](https://img.shields.io/badge/core-NumPy%20%2B%20SciPy-013243?style=flat-square&logo=numpy&logoColor=white)](pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-mypy%20strict%20%7C%20PEP%20561-2A6DB2?style=flat-square)](pyproject.toml)
[![Code Style](https://img.shields.io/badge/code%20style-ruff-D7FF64?style=flat-square&logo=ruff&logoColor=111111)](https://docs.astral.sh/ruff/)
[![Version](https://img.shields.io/badge/version-0.1.0-0D9488?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](LICENSE)

[Installation](#installation) • [Quickstart](#quickstart) • [Operators](#operators-at-a-glance) • [Examples](#usage-examples) • [Validity](#validity-boundaries) • [Docs](#documentation) • [API](#public-api) • [Citation](#citation)

</div>

---

Standard split-conformal prediction assumes passive, exchangeable data. Closed-loop systems break that assumption through candidate selection, correlated rollouts, delayed labels, and distribution shift.

`confloop` provides the core statistical operators for closed-loop uncertainty quantification in under 1,800 lines of strictly typed Python. Core installation depends only on `numpy>=1.26` and `scipy>=1.13`, with zero deep-learning or simulation dependencies.

```mermaid
flowchart LR
    A["Predictions & Pool / Stream"] --> B["selection.py (C-thin BH)"]
    A --> C["mondrian.py (PAC Strata)"]
    A --> D["tracking.py (Delayed Phase-ACI+)"]
    B --> E["cascade.py (BettingCUSUM + JCGM 106)"]
    C --> E
    D --> E
    E --> F["Decisions: Select / Accept / Backup / Defer"]
    F -. "Disjoint Units, Causal Time, Isolated RNG" .-> G["metrics.py (Read-Only Diagnostics)"]
```

## Key Properties

- **Minimal core footprint**: pure `NumPy` + `SciPy`, `py.typed` (PEP 561), `mypy --strict`, zero heavy core imports (`torch`, `scikit-learn`, `botorch`, `ribs`, `mujoco`).
- **Explicit statistical contracts**: exact finite-sample FDR selection, PAC Beta-Binomial calibration, anytime-valid e-process alarms, delayed periodic quantile tracking, and JCGM 101/106 guard-band deferral.
- **Built-in anti-leakage checks**: rejects duplicate or overlapping unit IDs, blocks lookahead timestamps in delayed tracking, and keeps diagnostic evaluation isolated from control state.

> [!IMPORTANT]
> `confloop` separates calibration guarantees by assumption class. Read [Validity Boundaries](#validity-boundaries) before picking an operator for production or benchmark runs.

## Installation

Install from source with `pip` or `uv`:

```bash
pip install git+https://github.com/Narden91/confloop.git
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

Optional ecosystem extras (`qd`, `bo`, `sk`, `torch`) are declared lazily in [`pyproject.toml`](pyproject.toml) and are never required to import or run core operators.

## Quickstart

```python
import numpy as np
from confloop import BatchConformalSelector, GuardBandDeferral

rng = np.random.default_rng(42)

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
guard = GuardBandDeferral(tolerance_low=-1.0, tolerance_high=1.0, u_ref=0.05, min_tur=4.0)
decision = guard.decide(lower=-0.4, upper=0.6, u_ai=0.25)

print(f"selected={res.selected_index.tolist()}, decision={decision.decision}, TUR={decision.tur:.1f}")
```

## Operators at a Glance

| Operator | Module | Problem Addressed | Core Method |
| :--- | :--- | :--- | :--- |
| `BatchConformalSelector` | `confloop.selection` | Candidate selection under a fixed batch capacity | Role-randomized split, lexicographic p-values, BH selection, `C-thin` uniform thinning |
| `MondrianHorizonCalibrator` | `confloop.mondrian` | Correlated multi-step rollouts and heteroscedastic regimes | Unit-isolated Mondrian strata, PAC Beta-Binomial quantiles, calibration-only spread scaling |
| `DelayBlockTracker` | `confloop.tracking` | Periodic series with delayed feedback `K` | Unclipped `Phase-ACI+` quantile tracking with shrunk geometric phase scales |
| `CalSelectPlus` & `MatchedClockControls` | `confloop.tracking` | Selecting calendar granularity without lookahead | Chronological Winkler-loss selection and zero-parameter clock baselines (`coarse`, `T`, `week_phase_2T`) |
| `ConformalCascadeGate` | `confloop.cascade` | Online shift detection and conformity routing | `BettingCUSUM` e-process martingale paired with `GuardBandDeferral` (JCGM 101/106) |
| Diagnostic Metrics | `confloop.metrics` | Statistical evaluation of closed-loop runs | Beta-Binomial check, Winkler score, FDP/FCR, tie-averaged AURC, moving-block bootstrap CI, Holm-Bonferroni |

## Usage Examples

### 1. Episode-Isolated Mondrian PAC Calibration

```python
import numpy as np
from confloop import MondrianHorizonCalibrator, pac_beta_binomial_quantile

rng = np.random.default_rng(7)
n_cal, n_test = 240, 120

cal = MondrianHorizonCalibrator(n_strata=4, alpha=0.10, delta=0.10, min_stratum_size=40)
pred_cal = rng.normal(size=n_cal)
spread_cal = rng.uniform(0.5, 1.5, size=n_cal)
y_cal = pred_cal + spread_cal * rng.normal(scale=0.8, size=n_cal)

table = cal.fit_horizon(
    horizon=1,
    pred_returns=pred_cal,
    target_returns=y_cal,
    raw_spreads=spread_cal,
    unit_ids=[f"ep_cal_{i}" for i in range(n_cal)],
)

pred_test = rng.normal(size=n_test)
spread_test = rng.uniform(0.5, 1.5, size=n_test)
y_test = pred_test + spread_test * rng.normal(scale=0.8, size=n_test)
test_ids = [f"ep_test_{i}" for i in range(n_test)]

lo, hi = cal.predict_interval(1, pred_test, spread_test, unit_ids=test_ids)
per_stratum = cal.stratum_coverage(1, pred_test, y_test, spread_test, unit_ids=test_ids)
q_pac = pac_beta_binomial_quantile(np.abs(y_cal - pred_cal), alpha=0.10, delta=0.05)

print(f"strata={table.num_strata}, min_cov={min(per_stratum.values()):.3f}, q_pac={q_pac:.3f}")
```

### 2. Delayed-Feedback Periodic Tracking (`Phase-ACI+`)

```python
import numpy as np
from confloop import DelayBlockTracker

rng = np.random.default_rng(11)
n = 960
t = np.arange(n, dtype=np.float64)
phases = np.arange(n) % 24
scale = 0.25 + 2.5 * np.sin(2.0 * np.pi * phases / 24.0) ** 2
residuals = np.abs(rng.normal(scale=scale))

tracker = DelayBlockTracker(alpha=0.10, period=24, eta_blk=0.30)
tracker.fit_scale(residuals[:480], phases[:480], fit_timestamps=t[:480])
tracker.calibrate(residuals[480:720], phases[480:720], cal_timestamps=t[480:720])

half_widths, diag = tracker.track(
    residuals[720:], phases[720:], origins=t[720:], horizon=24
)
print(f"granularity={diag['selected_granularity']}, cov={diag['interval_cov']:.3f}, mean_hw={half_widths.mean():.3f}")
```

### 3. Shift Detection and Three-Tier Conformity Routing

```python
from confloop import ConformalCascadeGate, GuardBandDeferral
from confloop.cascade import BettingCUSUM

cusum = BettingCUSUM(alpha=0.05, kappa=0.5)
guard = GuardBandDeferral(tolerance_low=0.0, tolerance_high=10.0, u_ref=0.1, min_tur=4.0)
router = ConformalCascadeGate(cusum=cusum, guard_band=guard, confirm_windows=2)

# Nominal interval inside [0.0, 10.0] with TUR = 0.5 / 0.1 = 5.0 -> fast tier
out_ok = router.route(p_value=0.45, interval=(2.0, 4.0), u_ai=0.5)
# Interval straddling upper tolerance 10.0 -> slow/human deferral tier
out_defer = router.route(p_value=0.40, interval=(9.2, 10.6), u_ai=0.5)

print(out_ok.tier, out_ok.reason, "|", out_defer.tier, out_defer.reason)
```

### 4. Evaluation Metrics

```python
import numpy as np
from confloop.metrics import (
    aurc,
    beta_binomial_coverage_check,
    holm_bonferroni,
    moving_block_bootstrap_ci,
    winkler_score,
)

rng = np.random.default_rng(3)
y_hat = rng.normal(size=200)
spread = rng.uniform(0.6, 1.4, size=200)
y = y_hat + spread * rng.normal(size=200)
lo, hi = y_hat - 1.65 * spread, y_hat + 1.65 * spread
covered = (y >= lo) & (y <= hi)

bb = beta_binomial_coverage_check(covered, n_cal=200, alpha=0.10)
scores = winkler_score(y, lo, hi, alpha=0.10)
mean_w, ci_lo, ci_hi = moving_block_bootstrap_ci(scores, block_len=16, n_boot=500, rng=rng)
risk_area = aurc(risks=(~covered).astype(float), scores=hi - lo)
adj_p = holm_bonferroni([0.01, 0.04, 0.20])

print(f"within_band={bb['within_band']}, winkler={mean_w:.2f} [{ci_lo:.2f}, {ci_hi:.2f}], aurc={risk_area:.4f}, p_adj={adj_p.round(3).tolist()}")
```

## Validity Boundaries

| Operator / Function | Guarantee Class | Required Assumptions & Scope |
| :--- | :--- | :--- |
| `BatchConformalSelector` (`strategy="thin"`) | Finite-sample exact | Conditional FDR `<= q` given past rounds under exchangeable batch scores; uniform thinning keeps validity when discoveries exceed capacity. |
| `BatchConformalSelector` (`strategy="rank"`) | Negative control (invalid) | Ranking discoveries by predicted score breaks exchangeability when capacity binds and can exceed `q`. |
| `pac_beta_binomial_quantile` & `MondrianHorizonCalibrator` | Finite-sample PAC | Training-conditional coverage `>= 1 - alpha` with probability `>= 1 - delta` on independent calibration units; returns `+inf` if a stratum cannot certify `(alpha, delta)`. |
| `weighted_conformal_quantile` | Finite-sample weighted | Weighted split-conformal coverage bound with exact total-variation shift term (Barber et al., 2023). |
| `BettingCUSUM` | Anytime-valid e-process | Ville's inequality bounds null false-alarm rate at `<= alpha` across arbitrary optional stopping times under i.i.d. uniform p-values. |
| `DelayBlockTracker` (`Phase-ACI+`) | Shift-tolerant asymptotic | Tracks nonstationary periodic series under feedback delay `K`, targeting `O(1 / N_eff)` coverage error rather than finite-sample exactness. |
| `GuardBandDeferral` | Metrology rule (JCGM 101/106) | Classifies intervals against `[T_L, T_U]` without `1/sqrt(T)` or `1/sqrt(n_cal)` shrinkage; TUR assumes valid `u_ai` and `u_ref`. |

## Public API

Top-level imports from `confloop`:

- **Classes**: `BatchConformalSelector`, `MondrianHorizonCalibrator`, `DelayBlockTracker`, `CalSelectPlus`, `GuardBandDeferral`, `ConformalCascadeGate`
- **Functions**: `bh_select`, `uniform_thin`, `pac_beta_binomial_quantile`, `weighted_conformal_quantile`
- **Metadata**: `__version__`

Additional submodule symbols:

- `confloop.selection`: `lexicographic_pvalues`, `BatchSplit`, `SelectionResult`
- `confloop.mondrian`: `MondrianTable`
- `confloop.tracking`: `MatchedClockControls`
- `confloop.cascade`: `BettingCUSUM`, `GuardDecision`, `CascadeDecision`
- `confloop.metrics`: `beta_binomial_coverage_check`, `winkler_score`, `fdp_fcr`, `aurc`, `moving_block_bootstrap_ci`, `holm_bonferroni`

## Documentation

Detailed guides and architecture notes live in [`docs/`](docs/index.md):

- [Documentation Home](docs/index.md) — Closed-loop failure modes and operator selection table.
- [Architecture](docs/architecture.md) — Package layout, module dependency graph, immutability, and isolation checks.
- [Operators Guide](docs/operators.md) — Mathematical definitions and runnable examples for `selection`, `mondrian`, `tracking`, and `cascade`.
- [Validity Boundaries](docs/validity.md) — Guarantee tiers, required assumptions, negative controls, and JCGM 101/106 rules.
- [Metrics & Anti-Leakage Contracts](docs/metrics-and-contracts.md) — Read-only diagnostic functions and runtime leakage guards.
- [API Reference](docs/api-reference.md) — Full public signatures, dataclasses, and exceptions.

## Development

Run the full local quality suite from the repository root:

```bash
ruff check .
mypy --strict src/confloop
pytest -q
```

The test suite covers Hypothesis property checks over 500 exchangeable batches (`C-thin` vs `C-rank` negative control), 1,000-draw Monte Carlo checks for `pac_beta_binomial_quantile`, delayed tracking under heavy periodic shifts (`K in {1, 24, 96}`), anytime-valid optional stopping up to `t = 2000`, anti-leakage checks, and subprocess import isolation blocking heavy optional dependencies.

## References

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*.
- Jin, Y., & Candès, E. J. (2023). Selection by prediction with conformal p-values. *Journal of Machine Learning Research*.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *Asian Conference on Machine Learning (ACML)*.
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics*.
- Gibbs, I., & Candès, E. J. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems (NeurIPS)*.
- Vovk, V., & Wang, R. (2021). E-values: Calibration, combination and applications. *The Annals of Statistics*.
- JCGM 101:2008. *Evaluation of measurement data — Propagation of distributions using a Monte Carlo method*. BIPM.
- JCGM 106:2012. *Evaluation of measurement data — The role of measurement uncertainty in conformity assessment*. BIPM.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{nardone2026confloop,
  author  = {Nardone, Emanuele},
  title   = {confloop: Closed-Loop Conformal Prediction in Python},
  version = {0.1.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/Narden91/confloop}
}
```

## License

Released under the [MIT License](LICENSE).
