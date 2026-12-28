# Validity Boundaries and Statistical Assumptions

Conformal methods only hold when their statistical assumptions match the closed-loop regime. `confloop` classifies every operator into an explicit guarantee tier so you can separate finite-sample proofs from asymptotic trackers and negative controls.

## Guarantee Matrix

| Operator / Function | Guarantee Tier | Mathematical Statement | Assumptions & Failure Modes |
| :--- | :--- | :--- | :--- |
| `BatchConformalSelector` (`strategy="thin"`) | **Finite-sample exact** | $\mathbb{E}[\mathrm{FDP}(S_t) \mid \mathcal{G}_t] \le q$ | Within-round calibration and test scores are exchangeable given past rounds $\mathcal{G}_t$. Fails if calibration labels leak into splits or scores. |
| `BatchConformalSelector` (`strategy="rank"`) | **Negative control (invalid)** | No FDR bound when $|D_t| > c_t$ | Ranking discoveries by predicted score selects on test residuals and can push FDR well above $q$. Included deliberately for ablation tests. |
| `pac_beta_binomial_quantile` & `MondrianHorizonCalibrator` | **Finite-sample PAC** | $\mathbb{P}_{\mathrm{cal}}(\mathbb{P}_{\mathrm{test}}(Y \in C(X) \mid D_{\mathrm{cal}}) \ge 1 - \alpha) \ge 1 - \delta$ | Calibration units are independent and identically distributed within each stratum. Returns $+\infty$ if stratum count $m_g$ cannot certify $(\alpha, \delta / G)$. |
| `weighted_conformal_quantile` | **Finite-sample weighted** | Coverage $\ge 1 - \alpha - \sum_i \tilde{w}_i \, d_{\mathrm{TV}}(P_i, P_{n+1})$ | Requires finite non-negative weights summing strictly above zero. Returns $+\infty$ if test weight prevents cumulative mass from reaching $1 - \alpha$ (unless `cap_at_max=True`). |
| `BettingCUSUM` | **Anytime-valid e-process** | $\mathbb{P}_{H_0}(\exists t \ge 1 : M_t \ge 1 / \alpha) \le \alpha$ | Under $H_0$, p-values are i.i.d. (or super-uniform conditional on past). Violated if serial correlation creates clustered tiny p-values without decorrelation. |
| `DelayBlockTracker` (`Phase-ACI+`) | **Shift-tolerant asymptotic** | Long-run coverage error targets $O(1 / N_{\mathrm{eff}})$ | No finite-sample marginal guarantee under arbitrary shift; protects stability under periodic scale shifts and feedback delay $K$ via delay-normalized unclipped updates. |
| `MatchedClockControls` | **Zero-parameter baseline** | Split-conformal per calendar bin under stationary periodic law | Diagnostic control: tests whether adaptive tracking beats fixed calendar quantiles (`coarse`, `T`, `week_phase_2T`). |
| `GuardBandDeferral` | **Metrology decision rule** | JCGM 101/106 conformity zones with `u_ref` and `TUR` | Classification accuracy requires calibrated input intervals $[L, U]$ and honest `u_ai` and `u_ref`. |

---

## Key Statistical Subtlety Checks

### 1. Why `C-thin` Works and `C-rank` Fails
When Benjamini–Hochberg returns more discoveries than evaluation capacity ($|D_t| > c_t$), choosing the top $c_t$ candidates by predicted score (`C-rank`) concentrates selection on candidates whose surrogate predictions are most optimistic—often false discoveries with large positive prediction errors. Drawing $c_t$ discoveries uniformly without replacement (`C-thin`) leaves the expected FDP equal to $\mathbb{E}[\mathrm{FDP}(D_t) \mid \mathcal{G}_t] \le q$ by symmetry of hypergeometric sampling.

### 2. Why Unit Isolation Is Mandatory for PAC Calibration
In sequential control or episodic tasks, consecutive timesteps inside the same episode share initial state and dynamics. Putting 100 timesteps from 5 episodes into split calibration treats the sample size as $m = 100$ when the effective independent sample size is $m = 5$. `MondrianHorizonCalibrator` requires unique `unit_ids` by default so calibration counts reflect independent units, and `pac_beta_binomial_quantile` returns $+\infty$ rather than issuing an uncertified finite bound when a stratum is too small.

### 3. Why `Phase-ACI+` Tracks Unclipped Quantiles and Scales by Delay $K$
Under multi-step feedback delay $K$, naive adaptive conformal updates apply $K$ correlated miss steps before the first adjusted interval is observed, causing oscillatory overshooting or collapse. `DelayBlockTracker` divides the effective step size by $K = \max(1, \lceil H / \Delta t_{\min} \rceil)$, keeps the internal tracker $\tilde{q}_j \in \mathbb{R}$ unclipped so negative excursions preserve unbiased average drift, and clamps only the returned half-width at $\max(0, \tilde{q}_j)$.

### 4. Why `GuardBandDeferral` Forbids $1/\sqrt{T}$ and $1/\sqrt{n_{\mathrm{cal}}}$ Shrinkage
In conformity assessment (JCGM 101/106), a prediction interval covers a **future individual measurement**, not the mean of an ensemble or calibration set. Dividing ensemble spread by $\sqrt{T}$ (standard error of the mean) or calibration width by $\sqrt{n_{\mathrm{cal}}}$ collapses predictive uncertainty toward zero as sample count grows and produces invalid overconfident accepts near $[T_L, T_U]$. `GuardBandDeferral.decide_from_samples` computes sample standard deviation with `ddof=1` directly without $1/\sqrt{T}$ scaling, and flags any interval straddling $T_L$ or $T_U$ as `"defer"`.
