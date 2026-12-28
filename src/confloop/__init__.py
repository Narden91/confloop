"""confloop: Closed-loop conformal prediction in pure NumPy and SciPy."""

from __future__ import annotations

from confloop.cascade import ConformalCascadeGate, GuardBandDeferral
from confloop.mondrian import MondrianHorizonCalibrator, pac_beta_binomial_quantile
from confloop.selection import BatchConformalSelector, bh_select, uniform_thin
from confloop.tracking import CalSelectPlus, DelayBlockTracker, weighted_conformal_quantile

__version__ = "0.1.0"

__all__ = [
    "BatchConformalSelector",
    "CalSelectPlus",
    "ConformalCascadeGate",
    "DelayBlockTracker",
    "GuardBandDeferral",
    "MondrianHorizonCalibrator",
    "__version__",
    "bh_select",
    "pac_beta_binomial_quantile",
    "uniform_thin",
    "weighted_conformal_quantile",
]
