"""Anytime-valid shift detection, JCGM 101/106 guard-band deferral, and cascade routing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from confloop._contracts import (
    as_finite_1d,
    as_finite_float,
    as_non_bool_int,
    make_rng,
    reject_guarded,
    validate_probability,
)


def online_conformal_pvalue(
    past_scores: ArrayLike,
    current_score: float,
    rng: np.random.Generator | int | None = None,
    *,
    tie_key: float | None = None,
) -> float:
    """Compute Vovk's smoothed online conformal p-value for sequential e-processes.

    Given exchangeable nonconformity scores ``(s_1, ..., s_{t-1}, s_t)`` where larger values
    indicate less conforming points, the smoothed online p-value
    ``(|{i < t : s_i > s_t}| + tau * (|{i < t : s_i == s_t}| + 1)) / t`` with
    ``tau ~ Unif(0, 1)`` is strictly i.i.d. ``Unif(0, 1)`` across steps ``t = 1, 2, ...``,
    satisfying the conditional super-uniformity hypothesis required by :class:`BettingCUSUM`.
    """
    reject_guarded(past_scores, current_score, rng, tie_key, context="online_conformal_pvalue")
    past = as_finite_1d(past_scores, "past_scores", allow_empty=True)
    curr = as_finite_float(current_score, "current_score")
    tau = (
        float(make_rng(rng).uniform(0.0, 1.0))
        if tie_key is None
        else validate_probability(tie_key, "tie_key", open_low=False, open_high=False)
    )
    if past.size == 0:
        return tau
    n_gt = int(np.count_nonzero(past > curr))
    n_eq = int(np.count_nonzero(past == curr))
    return float((n_gt + tau * (n_eq + 1)) / (past.size + 1))


def _normalize_kappas(kappa: float | Sequence[float]) -> tuple[float, ...]:
    reject_guarded(kappa, context="kappa")
    if isinstance(kappa, (str, bytes)):
        raise TypeError("kappa must be a float or sequence of floats, not str/bytes.")
    if isinstance(kappa, Sequence):
        if len(kappa) == 0:
            raise ValueError("kappa sequence must be non-empty.")
        return tuple(validate_probability(k, "kappa") for k in kappa)
    return (validate_probability(kappa, "kappa"),)


class BettingCUSUM:
    """Anytime-valid conformal e-process martingale or Page-CUSUM e-detector.

    Warning
    -------
    Ville's anytime-valid guarantee ``P_{H0}(exists t: M_t >= 1/alpha) <= alpha`` requires
    sequentially super-uniform p-values conditional on past observations ``F_{t-1}`` (such as
    smoothed online/transductive p-values from :func:`online_conformal_pvalue`). Do **not**
    feed p-values computed against a fixed split-conformal calibration set into
    ``BettingCUSUM``: shared calibration-set dependence introduces persistent cross-step
    correlation and can inflate false-alarm rates above ``alpha``.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        *,
        kappa: float | Sequence[float] = 0.5,
        bet_fraction: float = 1.0,
        p_floor: float = 1e-4,
        mode: Literal["mixture", "page_cusum"] = "mixture",
    ) -> None:
        reject_guarded(alpha, kappa, bet_fraction, p_floor, mode, context="BettingCUSUM.__init__")
        if mode not in ("mixture", "page_cusum"):
            raise ValueError(f"mode must be 'mixture' or 'page_cusum'; got {mode!r}.")
        self.alpha = validate_probability(alpha, "alpha")
        self._kappas = _normalize_kappas(kappa)
        self.bet_fraction = validate_probability(bet_fraction, "bet_fraction", open_high=False)
        self.p_floor = validate_probability(p_floor, "p_floor")
        self.mode: Literal["mixture", "page_cusum"] = mode
        self._threshold = 1.0 / self.alpha
        n_k = len(self._kappas)
        self._reserves: list[float] = [0.0] * n_k
        self._budgets: list[float] = [1.0] * n_k
        self._wealths: list[float] = [1.0] * n_k
        self._wealth = 1.0
        self._steps = 0
        self._refresh_bet_params()

    def _refresh_bet_params(self) -> None:
        self._one_minus_bet = 1.0 - self.bet_fraction
        self._bet_kappas = tuple(self.bet_fraction * k for k in self._kappas)
        self._exponents = tuple(k - 1.0 for k in self._kappas)
        self._bk_arr: NDArray[np.float64] = np.asarray(self._bet_kappas, dtype=np.float64)
        self._exp_arr: NDArray[np.float64] = np.asarray(self._exponents, dtype=np.float64)
        self._single_kappa = len(self._kappas) == 1
        self._bk0 = self._bet_kappas[0]
        self._exp0 = self._exponents[0]
        self._inv_n_k = 1.0 / len(self._kappas)
        self._is_mixture = self.mode == "mixture"

    def reset(self) -> None:
        """Reset e-process state to M_0 = 1 across all mixture components."""
        n_k = len(self._kappas)
        self._reserves = [0.0] * n_k
        self._budgets = [1.0] * n_k
        self._wealths = [1.0] * n_k
        self._wealth = 1.0
        self._steps = 0

    def update(self, p_value: float) -> bool:
        """Ingest one conformal p-value in [0, 1] and return whether wealth >= 1/alpha."""
        if type(p_value) is float and 0.0 <= p_value <= 1.0:
            p = p_value
        else:
            p = validate_probability(p_value, "p_value", open_low=False, open_high=False)
        steps = self._steps + 1
        self._steps = steps
        p_eff = p if p > self.p_floor else self.p_floor
        if self._single_kappa:
            e_t = self._one_minus_bet + self._bk0 * math.pow(p_eff, self._exp0)
            if self._is_mixture:
                pi_t = 1.0 / (steps * (steps + 1))
                budget_t = 1.0 / (steps + 1)
                r0 = (self._reserves[0] + pi_t) * e_t
                w0 = r0 + budget_t
                self._reserves[0] = r0
                self._budgets[0] = budget_t
                self._wealths[0] = w0
                self._wealth = w0
                return w0 >= self._threshold
            w_prev = self._wealths[0]
            w0 = (w_prev if w_prev > 1.0 else 1.0) * e_t
            self._wealths[0] = w0
            self._wealth = w0
            return w0 >= self._threshold

        one_minus_bet = self._one_minus_bet
        bet_kappas = self._bet_kappas
        exponents = self._exponents
        wealths = self._wealths
        if self._is_mixture:
            pi_t = 1.0 / (steps * (steps + 1))
            budget_t = 1.0 / (steps + 1)
            reserves = self._reserves
            budgets = self._budgets
            for idx in range(len(bet_kappas)):
                e_t = one_minus_bet + bet_kappas[idx] * math.pow(p_eff, exponents[idx])
                r_i = (reserves[idx] + pi_t) * e_t
                reserves[idx] = r_i
                budgets[idx] = budget_t
                wealths[idx] = r_i + budget_t
        else:
            for idx in range(len(bet_kappas)):
                e_t = one_minus_bet + bet_kappas[idx] * math.pow(p_eff, exponents[idx])
                w_prev = wealths[idx]
                wealths[idx] = (w_prev if w_prev > 1.0 else 1.0) * e_t
        wealth = math.fsum(wealths) * self._inv_n_k
        self._wealth = wealth
        return wealth >= self._threshold

    def update_batch(self, p_values: ArrayLike) -> NDArray[np.bool_]:
        """Ingest a 1D batch of conformal p-values and return boolean alarm flags per step."""
        reject_guarded(p_values, context="BettingCUSUM.update_batch")
        p_arr = as_finite_1d(p_values, "p_values", allow_empty=True)
        if p_arr.size == 0:
            return np.empty((0,), dtype=np.bool_)
        if np.any((p_arr < 0.0) | (p_arr > 1.0)):
            raise ValueError("p_values must lie in [0, 1].")

        p_eff = np.maximum(p_arr, self.p_floor)
        n = p_eff.size
        alarms = [False] * n
        threshold = self._threshold
        steps = self._steps

        if self._single_kappa:
            e_list: list[float] = (self._one_minus_bet + self._bk0 * np.power(p_eff, self._exp0)).tolist()
            if self._is_mixture:
                r0 = self._reserves[0]
                b0 = self._budgets[0]
                w0 = self._wealths[0]
                for i, e_t in enumerate(e_list):
                    steps += 1
                    pi_t = 1.0 / (steps * (steps + 1))
                    b0 = 1.0 / (steps + 1)
                    r0 = (r0 + pi_t) * e_t
                    w0 = r0 + b0
                    alarms[i] = w0 >= threshold
                self._reserves[0] = r0
                self._budgets[0] = b0
                self._wealths[0] = w0
                self._wealth = w0
            else:
                w0 = self._wealths[0]
                for i, e_t in enumerate(e_list):
                    steps += 1
                    w0 = (w0 if w0 > 1.0 else 1.0) * e_t
                    alarms[i] = w0 >= threshold
                self._wealths[0] = w0
                self._wealth = w0
            self._steps = steps
            return np.asarray(alarms, dtype=np.bool_)

        e_rows: list[list[float]] = (
            self._one_minus_bet + self._bk_arr * np.power(p_eff[:, None], self._exp_arr)
        ).tolist()
        n_k = len(self._kappas)
        inv_n_k = self._inv_n_k
        wealths = self._wealths
        if self._is_mixture:
            reserves = self._reserves
            budgets = self._budgets
            for i, e_row in enumerate(e_rows):
                steps += 1
                pi_t = 1.0 / (steps * (steps + 1))
                b_t = 1.0 / (steps + 1)
                for idx in range(n_k):
                    r_i = (reserves[idx] + pi_t) * e_row[idx]
                    reserves[idx] = r_i
                    budgets[idx] = b_t
                    wealths[idx] = r_i + b_t
                w_avg = math.fsum(wealths) * inv_n_k
                alarms[i] = w_avg >= threshold
        else:
            for i, e_row in enumerate(e_rows):
                steps += 1
                for idx in range(n_k):
                    w_prev = wealths[idx]
                    wealths[idx] = (w_prev if w_prev > 1.0 else 1.0) * e_row[idx]
                w_avg = math.fsum(wealths) * inv_n_k
                alarms[i] = w_avg >= threshold
        self._steps = steps
        self._wealth = math.fsum(wealths) * inv_n_k
        return np.asarray(alarms, dtype=np.bool_)

    def state_dict(self) -> dict[str, Any]:
        """Serialize BettingCUSUM hyperparameters and e-process state to JSON-safe primitives."""
        return {
            "alpha": self.alpha,
            "kappas": list(self._kappas),
            "bet_fraction": self.bet_fraction,
            "p_floor": self.p_floor,
            "mode": self.mode,
            "steps": self._steps,
            "reserves": list(self._reserves),
            "budgets": list(self._budgets),
            "wealths": list(self._wealths),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore BettingCUSUM hyperparameters and e-process state from ``state_dict()``."""
        reject_guarded(state, context="BettingCUSUM.load_state_dict")
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a Mapping; got {type(state).__name__}.")
        required = {
            "alpha",
            "kappas",
            "bet_fraction",
            "p_floor",
            "mode",
            "steps",
            "reserves",
            "budgets",
            "wealths",
        }
        missing = required.difference(state.keys())
        if missing:
            raise KeyError(f"Missing keys in BettingCUSUM state_dict: {sorted(missing)}")

        mode = state["mode"]
        if mode not in ("mixture", "page_cusum"):
            raise ValueError(f"mode must be 'mixture' or 'page_cusum'; got {mode!r}.")
        alpha = validate_probability(state["alpha"], "alpha")
        kappas = _normalize_kappas(state["kappas"])
        bet_fraction = validate_probability(state["bet_fraction"], "bet_fraction", open_high=False)
        p_floor = validate_probability(state["p_floor"], "p_floor")
        steps = as_non_bool_int(state["steps"], "steps", minimum=0)

        n_k = len(kappas)
        parsed: dict[str, list[float]] = {}
        for key in ("reserves", "budgets", "wealths"):
            raw_seq = state[key]
            if isinstance(raw_seq, (str, bytes)) or not isinstance(raw_seq, Sequence):
                raise TypeError(f"{key} must be a sequence of floats.")
            if len(raw_seq) != n_k:
                raise ValueError(f"{key} length ({len(raw_seq)}) must match len(kappas) ({n_k}).")
            parsed[key] = [as_finite_float(v, key, non_negative=True) for v in raw_seq]

        self.alpha = alpha
        self._kappas = kappas
        self.bet_fraction = bet_fraction
        self.p_floor = p_floor
        self.mode = mode
        self._threshold = 1.0 / alpha
        self._steps = steps
        self._reserves = parsed["reserves"]
        self._budgets = parsed["budgets"]
        self._wealths = parsed["wealths"]
        self._wealth = math.fsum(self._wealths) / n_k
        self._refresh_bet_params()

    @property
    def kappas(self) -> tuple[float, ...]:
        return self._kappas

    @property
    def kappa(self) -> float:
        return self._kappas[0]

    @property
    def wealth(self) -> float:
        return self._wealth

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def alarm(self) -> bool:
        return self._wealth >= self._threshold

    @property
    def steps(self) -> int:
        return self._steps


def welch_satterthwaite_df(u_components: ArrayLike, nu_components: ArrayLike) -> float:
    """Compute Welch-Satterthwaite effective degrees of freedom (JCGM 100 / GUM G.2b)."""
    reject_guarded(u_components, nu_components, context="welch_satterthwaite_df")
    u = as_finite_1d(u_components, "u_components", non_negative=True)
    nu = np.asarray(nu_components, dtype=np.float64)
    if nu.ndim != 1 or nu.size != u.size or np.any(np.isnan(nu)) or np.any(nu <= 0.0):
        raise ValueError("nu_components must be a 1D array of positive numbers (or +inf) matching u_components.")
    u_max = float(np.max(u))
    if u_max <= 0.0:
        raise ValueError("At least one uncertainty component in u_components must be strictly positive.")
    r = u / u_max
    r_sq_sum = float(np.sum(r * r))
    denom = float(np.sum(np.where(np.isinf(nu), 0.0, (r**4) / nu)))
    if denom == 0.0:
        return math.inf
    return (r_sq_sum * r_sq_sum) / denom


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """Result of JCGM 101/106 conformity guard-band evaluation."""

    decision: Literal["accept", "reject", "defer"]
    lower: float
    upper: float
    u_ai: float | None
    u_ref: float
    tur: float
    straddles_low: bool
    straddles_high: bool


class GuardBandDeferral:
    """JCGM 101/106 tolerance guard-band conformity gate without 1/sqrt(T) shrinkage."""

    def __init__(
        self,
        tolerance_low: float,
        tolerance_high: float,
        *,
        u_ref: float = 0.0,
        propagate_u_ref: bool = False,
        ref_coverage_factor: float = 1.96,
        min_tur: float | None = None,
        w_guard: float = 0.0,
    ) -> None:
        lo = as_finite_float(tolerance_low, "tolerance_low", allow_inf=True)
        hi = as_finite_float(tolerance_high, "tolerance_high", allow_inf=True)
        if not (lo < hi) or (math.isinf(lo) and math.isinf(hi)):
            raise ValueError("Require tolerance_low < tolerance_high with at least one finite bound.")
        u_r = as_finite_float(u_ref, "u_ref", non_negative=True)
        k_ref = as_finite_float(ref_coverage_factor, "ref_coverage_factor")
        if k_ref <= 0.0:
            raise ValueError("Require ref_coverage_factor > 0.")
        m_tur = as_finite_float(min_tur, "min_tur") if min_tur is not None else None
        if m_tur is not None and m_tur <= 0.0:
            raise ValueError("min_tur must be strictly positive when provided.")
        w_g = as_finite_float(w_guard, "w_guard", non_negative=True)
        self.tolerance_low, self.tolerance_high = lo, hi
        self.u_ref, self.propagate_u_ref = u_r, bool(propagate_u_ref)
        self.ref_coverage_factor, self.min_tur, self.w_guard = k_ref, m_tur, w_g

    def decide(self, lower: float, upper: float, *, u_ai: float | None = None) -> GuardDecision:
        """Classify [lower, upper] against [tolerance_low, tolerance_high]."""
        lo = as_finite_float(lower, "lower", allow_inf=True)
        hi = as_finite_float(upper, "upper", allow_inf=True)
        if lo > hi:
            raise ValueError(f"lower ({lo}) must not exceed upper ({hi}).")
        u_ai_val = as_finite_float(u_ai, "u_ai", non_negative=True) if u_ai is not None else None
        if self.propagate_u_ref and self.u_ref > 0.0 and math.isfinite(lo) and math.isfinite(hi):
            mid = 0.5 * (lo + hi)
            w_tot = math.hypot(0.5 * (hi - lo), self.ref_coverage_factor * self.u_ref)
            lo, hi = mid - w_tot, mid + w_tot
        if self.u_ref == 0.0:
            tur = math.inf
        elif u_ai_val is not None:
            tur = u_ai_val / self.u_ref
        elif self.min_tur is not None:
            raise ValueError("u_ai is required when min_tur is set and u_ref > 0.")
        else:
            tur = math.nan
        s_lo = bool(lo < self.tolerance_low <= hi)
        s_hi = bool(lo <= self.tolerance_high < hi)
        decision: Literal["accept", "reject", "defer"] = (
            "accept"
            if lo >= self.tolerance_low + self.w_guard and hi <= self.tolerance_high - self.w_guard
            else ("reject" if hi < self.tolerance_low or lo > self.tolerance_high else "defer")
        )
        if self.min_tur is not None and tur < self.min_tur:
            decision = "defer"
        return GuardDecision(decision, lo, hi, u_ai_val, self.u_ref, tur, s_lo, s_hi)

    def decide_batch(
        self,
        lowers: ArrayLike,
        uppers: ArrayLike,
        *,
        u_ai: ArrayLike | float | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Vectorized JCGM 101/106 evaluation over 1D lower/upper interval arrays."""
        reject_guarded(lowers, uppers, u_ai, context="GuardBandDeferral.decide_batch")
        lo_arr = np.asarray(lowers, dtype=np.float64)
        hi_arr = np.asarray(uppers, dtype=np.float64)
        if lo_arr.ndim != 1 or hi_arr.ndim != 1 or lo_arr.size != hi_arr.size:
            raise ValueError("lowers and uppers must be 1D arrays of equal length.")
        if np.any(np.isnan(lo_arr)) or np.any(np.isnan(hi_arr)):
            raise ValueError("lowers and uppers cannot contain NaN.")
        if np.any(lo_arr > hi_arr):
            raise ValueError("Each lower bound must not exceed its corresponding upper bound.")

        n = lo_arr.size
        u_ai_arr: NDArray[np.float64] | None
        if u_ai is None:
            if self.u_ref > 0.0 and self.min_tur is not None:
                raise ValueError("u_ai is required when min_tur is set and u_ref > 0.")
            u_ai_arr = None
        elif np.ndim(u_ai) == 0:
            u_scalar = as_finite_float(u_ai, "u_ai", non_negative=True)
            u_ai_arr = np.full(n, u_scalar, dtype=np.float64)
        else:
            u_ai_arr = as_finite_1d(u_ai, "u_ai", allow_empty=(n == 0), non_negative=True)
            if u_ai_arr.size != n:
                raise ValueError(f"u_ai length ({u_ai_arr.size}) must match lowers length ({n}).")

        lo_out = lo_arr.copy()
        hi_out = hi_arr.copy()
        if self.propagate_u_ref and self.u_ref > 0.0 and n > 0:
            fin = np.isfinite(lo_out) & np.isfinite(hi_out)
            if np.any(fin):
                mid = 0.5 * (lo_out[fin] + hi_out[fin])
                w_tot = np.hypot(0.5 * (hi_out[fin] - lo_out[fin]), self.ref_coverage_factor * self.u_ref)
                lo_out[fin] = mid - w_tot
                hi_out[fin] = mid + w_tot

        tur_out: NDArray[np.float64]
        if self.u_ref == 0.0:
            tur_out = np.full(n, math.inf, dtype=np.float64)
        elif u_ai_arr is not None:
            tur_out = u_ai_arr / self.u_ref
        else:
            tur_out = np.full(n, math.nan, dtype=np.float64)

        s_lo = (lo_out < self.tolerance_low) & (self.tolerance_low <= hi_out)
        s_hi = (lo_out <= self.tolerance_high) & (self.tolerance_high < hi_out)

        decisions: NDArray[Any]
        if n == 0:
            decisions = np.empty(0, dtype="<U6")
        else:
            accept_mask = (lo_out >= self.tolerance_low + self.w_guard) & (
                hi_out <= self.tolerance_high - self.w_guard
            )
            reject_mask = (hi_out < self.tolerance_low) | (lo_out > self.tolerance_high)
            decisions = np.where(accept_mask, "accept", np.where(reject_mask, "reject", "defer"))
            if self.min_tur is not None:
                decisions = np.where(tur_out < self.min_tur, "defer", decisions)

        return {
            "decisions": decisions,
            "lower": lo_out,
            "upper": hi_out,
            "tur": tur_out,
            "straddles_low": s_lo,
            "straddles_high": s_hi,
        }

    def decide_from_samples(
        self,
        ensemble_preds: ArrayLike,
        q_cal: float,
        *,
        mean_pred: float | None = None,
    ) -> GuardDecision:
        """Build conformal interval from ensemble sample std (ddof=1, no 1/sqrt(T)) and decide."""
        preds = as_finite_1d(ensemble_preds, "ensemble_preds")
        if preds.size < 2:
            raise ValueError("ensemble_preds must be a finite 1D array with at least 2 samples.")
        q_f = as_finite_float(q_cal, "q_cal", allow_inf=True, non_negative=True)
        mid = float(np.mean(preds)) if mean_pred is None else as_finite_float(mean_pred, "mean_pred")
        u_ai = float(np.std(preds, ddof=1))
        lo, hi = (-math.inf, math.inf) if math.isinf(q_f) else (mid - q_f * u_ai, mid + q_f * u_ai)
        return self.decide(lo, hi, u_ai=u_ai)

    def decide_set(self, prediction_set: Sequence[Any]) -> Literal["accept", "reject", "defer"]:
        """Defer nominal/ordinal prediction sets unless singleton."""
        reject_guarded(prediction_set, context="decide_set")
        if isinstance(prediction_set, (str, bytes)):
            raise TypeError("prediction_set must be a sequence of candidate labels, not str/bytes.")
        return "accept" if len(prediction_set) == 1 else "defer"


@dataclass(frozen=True, slots=True)
class CascadeDecision:
    """Routing decision from the 3-tier conformal cascade gate."""

    tier: Literal["fast", "backup", "slow"]
    reason: str
    cusum_wealth: float
    cusum_alarm: bool
    guard_decision: str | None
    tur: float | None


class ConformalCascadeGate:
    """Three-tier closed-loop router combining shift detection and JCGM 106 deferral."""

    def __init__(
        self,
        cusum: BettingCUSUM | None = None,
        guard_band: GuardBandDeferral | None = None,
        *,
        confirm_windows: int = 1,
        tau_oos: float | None = None,
        allow_backup: bool = True,
    ) -> None:
        reject_guarded(cusum, guard_band, confirm_windows, tau_oos, allow_backup, context="ConformalCascadeGate")
        c_win = as_non_bool_int(confirm_windows, "confirm_windows", minimum=1)
        tau_val = as_finite_float(tau_oos, "tau_oos", non_negative=True) if tau_oos is not None else None
        self.cusum, self.guard_band = cusum, guard_band
        self.confirm_windows, self.tau_oos, self.allow_backup = c_win, tau_val, bool(allow_backup)
        self.violation_streak = 0

    def reset(self) -> None:
        """Reset violation streak counter and attached BettingCUSUM state."""
        self.violation_streak = 0
        if self.cusum is not None:
            self.cusum.reset()

    def route(
        self,
        *,
        p_value: float | None = None,
        residual: float | None = None,
        threshold: float | None = None,
        interval: tuple[float, float] | None = None,
        backup_uncertainty: float | None = None,
        u_ai: float | None = None,
    ) -> CascadeDecision:
        """Route one step through fast, backup, or slow/human-reference tiers."""
        reject_guarded(
            p_value,
            residual,
            threshold,
            interval,
            backup_uncertainty,
            u_ai,
            context="ConformalCascadeGate.route",
        )
        if (residual is None) != (threshold is None):
            raise ValueError("residual and threshold must be supplied together.")
        if p_value is None and residual is None and interval is None:
            raise ValueError("At least one of p_value, (residual, threshold), or interval must be provided.")
        p_val = validate_probability(p_value, "p_value", open_low=False, open_high=False) if p_value is not None else None
        res_exceeded: bool | None = None
        if residual is not None and threshold is not None:
            res_f = as_finite_float(residual, "residual", non_negative=True)
            thr_f = as_finite_float(threshold, "threshold", non_negative=True)
            res_exceeded = res_f > thr_f
        b_unc = (
            as_finite_float(backup_uncertainty, "backup_uncertainty", non_negative=True)
            if backup_uncertainty is not None
            else None
        )
        guard_decision, tur = None, None
        if self.guard_band is not None and interval is not None:
            if len(interval) != 2:
                raise ValueError("interval must be a (lower, upper) 2-tuple.")
            gd = self.guard_band.decide(interval[0], interval[1], u_ai=u_ai)
            guard_decision, tur = gd.decision, gd.tur

        # Commit stateful updates only after all inputs pass validation.
        if res_exceeded is not None:
            self.violation_streak = self.violation_streak + 1 if res_exceeded else 0
        streak_alarm = self.violation_streak >= self.confirm_windows
        if self.cusum is not None and p_val is not None:
            self.cusum.update(p_val)
        cusum_wealth = self.cusum.wealth if self.cusum is not None else 1.0
        cusum_alarm = self.cusum.alarm if self.cusum is not None else False
        if guard_decision == "defer":
            return CascadeDecision("slow", "guard_band_defer", cusum_wealth, cusum_alarm, guard_decision, tur)
        if cusum_alarm or streak_alarm:
            if not self.allow_backup:
                return CascadeDecision("slow", "shift_alarm_no_backup", cusum_wealth, cusum_alarm, guard_decision, tur)
            if self.tau_oos is not None and (b_unc is None or b_unc > self.tau_oos):
                return CascadeDecision("slow", "shift_alarm_backup_oos", cusum_wealth, cusum_alarm, guard_decision, tur)
            reason = "cusum_alarm" if cusum_alarm else "residual_streak_alarm"
            return CascadeDecision("backup", reason, cusum_wealth, cusum_alarm, guard_decision, tur)
        reason = (
            "guard_band_accept"
            if guard_decision == "accept"
            else ("guard_band_reject" if guard_decision == "reject" else "nominal")
        )
        return CascadeDecision("fast", reason, cusum_wealth, cusum_alarm, guard_decision, tur)


__all__ = [
    "BettingCUSUM",
    "CascadeDecision",
    "ConformalCascadeGate",
    "GuardBandDeferral",
    "GuardDecision",
    "online_conformal_pvalue",
    "welch_satterthwaite_df",
]
