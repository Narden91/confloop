"""confloop: Closed-loop conformal prediction in pure NumPy and SciPy."""

from __future__ import annotations

from confloop.cascade import ConformalCascadeGate, GuardBandDeferral
from confloop.contracts import GuardedLabels, IsolatedRNGStreams, LeakageError
from confloop.mondrian import MondrianHorizonCalibrator, pac_beta_binomial_quantile
from confloop.selection import (
    BatchConformalSelector,
    bh_fcr_intervals,
    bh_select,
    uniform_thin,
    weighted_lexicographic_pvalues,
)
from confloop.tracking import CalSelectPlus, DelayBlockTracker, weighted_conformal_quantile

__version__ = "0.5.0"

__all__ = [
    "BatchConformalSelector",
    "CalSelectPlus",
    "ConformalCascadeGate",
    "DelayBlockTracker",
    "GuardBandDeferral",
    "GuardedLabels",
    "IsolatedRNGStreams",
    "LeakageError",
    "MondrianHorizonCalibrator",
    "__version__",
    "bh_fcr_intervals",
    "bh_select",
    "pac_beta_binomial_quantile",
    "uniform_thin",
    "weighted_conformal_quantile",
    "weighted_lexicographic_pvalues",
]
