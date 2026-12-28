"""Anytime-valid shift detection, JCGM 101/106 guard-band deferral, and cascade routing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from confloop._contracts import reject_guarded, validate_probability


def _as_float(value: Any, name: str, *, allow_inf: bool = False) -> float:
    reject_guarded(value, context=name)
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool.")
    val = float(value)
    if math.isnan(val) or (not allow_inf and math.isinf(val)):
        raise ValueError(f"{name} must be finite; got {value!r}." if not allow_inf else f"{name} cannot be NaN.")
    return val


class BettingCUSUM:
    """Anytime-valid conformal e-process martingale with reserve allocation."""

    def __init__(self, alpha: float = 0.05, *, kappa: float = 0.5, bet_fraction: float = 1.0, p_floor: float = 1e-4) -> None:
        reject_guarded(alpha, kappa, bet_fraction, p_floor, context="BettingCUSUM.__init__")
        self.alpha = validate_probability(alpha, "alpha")
        self.kappa = validate_probability(kappa, "kappa")
        self.bet_fraction = validate_probability(bet_fraction, "bet_fraction", open_high=False)
        self.p_floor = validate_probability(p_floor, "p_floor")
        self._threshold = 1.0 / self.alpha
        self._reserve, self._budget, self._wealth, self._steps = 0.0, 1.0, 1.0, 0

    def reset(self) -> None:
        """Reset martingale state to M_0 = R_0 + B_0 = 1."""
        self._reserve, self._budget, self._wealth, self._steps = 0.0, 1.0, 1.0, 0

    def update(self, p_value: float) -> bool:
        """Ingest one conformal p-value in [0, 1] and return whether wealth >= 1/alpha."""
        p = validate_probability(p_value, "p_value", open_low=False, open_high=False)
        self._steps += 1
        pi_t = 1.0 / (self._steps * (self._steps + 1))
        e_t = (1.0 - self.bet_fraction) + self.bet_fraction * self.kappa * (max(p, self.p_floor) ** (self.kappa - 1.0))
        self._reserve = (self._reserve + pi_t) * e_t
        self._budget = 1.0 / (self._steps + 1)
        self._wealth = self._reserve + self._budget
        return self.alarm

    @property
    def wealth(self) -> float: return self._wealth
    @property
    def threshold(self) -> float: return self._threshold
    @property
    def alarm(self) -> bool: return self._wealth >= self._threshold
    @property
    def steps(self) -> int: return self._steps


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
        self, tolerance_low: float, tolerance_high: float, *, u_ref: float = 0.0,
        propagate_u_ref: bool = False, ref_coverage_factor: float = 1.96, min_tur: float | None = None,
    ) -> None:
        lo, hi = _as_float(tolerance_low, "tolerance_low", allow_inf=True), _as_float(tolerance_high, "tolerance_high", allow_inf=True)
        if not (lo < hi) or (math.isinf(lo) and math.isinf(hi)):
            raise ValueError("Require tolerance_low < tolerance_high with at least one finite bound.")
        u_r, k_ref = _as_float(u_ref, "u_ref"), _as_float(ref_coverage_factor, "ref_coverage_factor")
        if u_r < 0.0 or k_ref <= 0.0:
            raise ValueError("Require u_ref >= 0 and ref_coverage_factor > 0.")
        m_tur = _as_float(min_tur, "min_tur") if min_tur is not None else None
        if m_tur is not None and m_tur <= 0.0:
            raise ValueError("min_tur must be strictly positive when provided.")
        self.tolerance_low, self.tolerance_high = lo, hi
        self.u_ref, self.propagate_u_ref = u_r, bool(propagate_u_ref)
        self.ref_coverage_factor, self.min_tur = k_ref, m_tur

    def decide(self, lower: float, upper: float, *, u_ai: float | None = None) -> GuardDecision:
        """Classify [lower, upper] against [tolerance_low, tolerance_high]."""
        lo, hi = _as_float(lower, "lower", allow_inf=True), _as_float(upper, "upper", allow_inf=True)
        if lo > hi:
            raise ValueError(f"lower ({lo}) must not exceed upper ({hi}).")
        u_ai_val = _as_float(u_ai, "u_ai") if u_ai is not None else None
        if u_ai_val is not None and u_ai_val < 0.0:
            raise ValueError("u_ai must be non-negative.")
        if self.propagate_u_ref and self.u_ref > 0.0 and math.isfinite(lo) and math.isfinite(hi):
            mid, w_tot = 0.5 * (lo + hi), math.hypot(0.5 * (hi - lo), self.ref_coverage_factor * self.u_ref)
            lo, hi = mid - w_tot, mid + w_tot
        if self.u_ref == 0.0:
            tur = math.inf
        elif u_ai_val is not None:
            tur = u_ai_val / self.u_ref
        elif self.min_tur is not None:
            raise ValueError("u_ai is required when min_tur is set and u_ref > 0.")
        else:
            tur = math.nan
        s_lo, s_hi = bool(lo < self.tolerance_low <= hi), bool(lo <= self.tolerance_high < hi)
        decision: Literal["accept", "reject", "defer"] = (
            "accept" if lo >= self.tolerance_low and hi <= self.tolerance_high
            else ("reject" if hi < self.tolerance_low or lo > self.tolerance_high else "defer")
        )
        if self.min_tur is not None and tur < self.min_tur:
            decision = "defer"
        return GuardDecision(decision, lo, hi, u_ai_val, self.u_ref, tur, s_lo, s_hi)

    def decide_from_samples(self, ensemble_preds: ArrayLike, q_cal: float, *, mean_pred: float | None = None) -> GuardDecision:
        """Build conformal interval from ensemble sample std (ddof=1, no 1/sqrt(T)) and decide."""
        reject_guarded(ensemble_preds, q_cal, mean_pred, context="decide_from_samples")
        preds = np.asarray(ensemble_preds, dtype=np.float64)
        if preds.ndim != 1 or preds.size < 2 or not np.all(np.isfinite(preds)):
            raise ValueError("ensemble_preds must be a finite 1D array with at least 2 samples.")
        q_f = _as_float(q_cal, "q_cal", allow_inf=True)
        if q_f < 0.0:
            raise ValueError("q_cal must be non-negative.")
        mid = float(np.mean(preds)) if mean_pred is None else _as_float(mean_pred, "mean_pred")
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
        self, cusum: BettingCUSUM | None = None, guard_band: GuardBandDeferral | None = None, *,
        confirm_windows: int = 1, tau_oos: float | None = None, allow_backup: bool = True,
    ) -> None:
        reject_guarded(cusum, guard_band, confirm_windows, tau_oos, allow_backup, context="ConformalCascadeGate")
        if isinstance(confirm_windows, bool) or not isinstance(confirm_windows, (int, np.integer)) or int(confirm_windows) < 1:
            raise ValueError("confirm_windows must be an integer >= 1.")
        tau_val = _as_float(tau_oos, "tau_oos") if tau_oos is not None else None
        if tau_val is not None and tau_val < 0.0:
            raise ValueError("tau_oos must be non-negative.")
        self.cusum, self.guard_band = cusum, guard_band
        self.confirm_windows, self.tau_oos, self.allow_backup = int(confirm_windows), tau_val, bool(allow_backup)
        self.violation_streak = 0

    def reset(self) -> None:
        """Reset violation streak counter and attached BettingCUSUM state."""
        self.violation_streak = 0
        if self.cusum is not None:
            self.cusum.reset()

    def route(
        self, *, p_value: float | None = None, residual: float | None = None, threshold: float | None = None,
        interval: tuple[float, float] | None = None, backup_uncertainty: float | None = None, u_ai: float | None = None,
    ) -> CascadeDecision:
        """Route one step through fast, backup, or slow/human-reference tiers."""
        reject_guarded(p_value, residual, threshold, interval, backup_uncertainty, u_ai, context="ConformalCascadeGate.route")
        if (residual is None) != (threshold is None):
            raise ValueError("residual and threshold must be supplied together.")
        if p_value is None and residual is None and interval is None:
            raise ValueError("At least one of p_value, (residual, threshold), or interval must be provided.")
        p_val = validate_probability(p_value, "p_value", open_low=False, open_high=False) if p_value is not None else None
        if residual is not None and threshold is not None:
            res_f, thr_f = _as_float(residual, "residual"), _as_float(threshold, "threshold")
            if res_f < 0.0 or thr_f < 0.0:
                raise ValueError("residual and threshold must be non-negative.")
            self.violation_streak = self.violation_streak + 1 if res_f > thr_f else 0
        streak_alarm = self.violation_streak >= self.confirm_windows
        b_unc = _as_float(backup_uncertainty, "backup_uncertainty") if backup_uncertainty is not None else None
        if b_unc is not None and b_unc < 0.0:
            raise ValueError("backup_uncertainty must be non-negative.")
        if self.cusum is not None and p_val is not None:
            self.cusum.update(p_val)
        cusum_wealth = self.cusum.wealth if self.cusum is not None else 1.0
        cusum_alarm = self.cusum.alarm if self.cusum is not None else False
        guard_decision, tur = None, None
        if self.guard_band is not None and interval is not None:
            if len(interval) != 2:
                raise ValueError("interval must be a (lower, upper) 2-tuple.")
            gd = self.guard_band.decide(interval[0], interval[1], u_ai=u_ai)
            guard_decision, tur = gd.decision, gd.tur
        if guard_decision == "defer":
            return CascadeDecision("slow", "guard_band_defer", cusum_wealth, cusum_alarm, guard_decision, tur)
        if cusum_alarm or streak_alarm:
            if not self.allow_backup:
                return CascadeDecision("slow", "shift_alarm_no_backup", cusum_wealth, cusum_alarm, guard_decision, tur)
            if self.tau_oos is not None and (b_unc is None or b_unc > self.tau_oos):
                return CascadeDecision("slow", "shift_alarm_backup_oos", cusum_wealth, cusum_alarm, guard_decision, tur)
            reason = "cusum_alarm" if cusum_alarm else "residual_streak_alarm"
            return CascadeDecision("backup", reason, cusum_wealth, cusum_alarm, guard_decision, tur)
        reason = "guard_band_accept" if guard_decision == "accept" else ("guard_band_reject" if guard_decision == "reject" else "nominal")
        return CascadeDecision("fast", reason, cusum_wealth, cusum_alarm, guard_decision, tur)


__all__ = ["BettingCUSUM", "CascadeDecision", "ConformalCascadeGate", "GuardBandDeferral", "GuardDecision"]
