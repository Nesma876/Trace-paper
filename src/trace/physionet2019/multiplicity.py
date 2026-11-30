"""Multiplicity limits for paired bootstrap estimates on fixed support."""
import numpy as np


def adjusted_percentile_limits(draws, family_size=16, alpha=.05):
    """Return finite-draw Bonferroni limits and counts for a fixed contrast family."""
    if family_size < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid family size or alpha")
    finite = np.asarray(draws)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan, np.nan, 0
    tail = alpha/(2*family_size)
    lo, hi = np.quantile(finite, [tail, 1-tail])
    return float(lo), float(hi), len(finite)
