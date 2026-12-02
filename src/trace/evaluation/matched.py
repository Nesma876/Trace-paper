"""Evaluation on matched observed support, with patients as the sampling unit."""
from math import erf, pi, sqrt

import numpy as np


def observed_errors(prediction, target, observed, *, horizon, kind, lag=1):
    """Return origin-by-variable sums and counts. Inputs are origin, lead, variable."""
    p, y, m = map(np.asarray, (prediction, target, observed))
    if p.shape != y.shape or p.shape != m.shape or p.ndim != 3 or m.dtype != bool:
        raise ValueError("Expected matched origin × lead × variable arrays with a Boolean mask")
    if not 1 <= horizon <= p.shape[1]:
        raise ValueError("Horizon outside supplied leads")
    if not np.isfinite(p[m]).all() or not np.isfinite(y[m]).all():
        raise ValueError("Observed targets and their forecasts must be finite")
    p, y = np.where(m, p, 0), np.where(m, y, 0)
    if kind == "endpoint":
        sl = slice(horizon - 1, horizon)
        error, use = p[:, sl] - y[:, sl], m[:, sl]
    elif kind == "prefix":
        error, use = p[:, :horizon] - y[:, :horizon], m[:, :horizon]
    elif kind == "increment":
        if not 1 <= lag < horizon:
            raise ValueError("An increment requires two distinct leads within the horizon")
        later, earlier = slice(lag, horizon), slice(0, horizon - lag)
        error = (p[:, later] - p[:, earlier]) - (y[:, later] - y[:, earlier])
        use = m[:, later] & m[:, earlier]
    else:
        raise ValueError(f"Unknown forecast property: {kind}")
    return np.where(use, abs(error), 0).sum(axis=1), use.sum(axis=1)


def patient_totals(origin_totals, patient):
    """Pool repeated origins within each patient, returning sorted patient rows."""
    values, patient = np.asarray(origin_totals), np.asarray(patient)
    if values.ndim != 2 or patient.shape != (len(values),):
        raise ValueError("Each origin needs one patient label")
    labels, index = np.unique(patient, return_inverse=True)
    total = np.zeros((len(labels), values.shape[1]), dtype=np.result_type(values, float))
    np.add.at(total, index, values)
    return total


def weighted_contributions(delta, counts):
    """Sum these patient-variable arrays to recover each estimand exactly."""
    d, n = np.asarray(delta, float), np.asarray(counts, float)
    if d.shape != n.shape or d.ndim != 2 or not np.isfinite(d).all() or not np.isfinite(n).all():
        raise ValueError("Expected aligned finite patient-by-variable statistics")
    if (n < 0).any() or np.any(d[n == 0] != 0) or not n.sum():
        raise ValueError("Counts must be nonnegative and identify nonempty support")
    variables, patients = n.sum(axis=0), n.sum(axis=1)
    return {
        "variable_macro": np.divide(d, variables * np.count_nonzero(variables),
                                    out=np.zeros_like(d), where=variables > 0),
        "patient_balanced": np.divide(d, patients[:, None] * np.count_nonzero(patients),
                                      out=np.zeros_like(d), where=patients[:, None] > 0),
        "observation_weighted": d / n.sum(),
    }


def patient_bootstrap(delta, counts, *, draws, seed):
    """Resample whole patient rows using the same indices for both forecasts."""
    d, n = np.asarray(delta), np.asarray(counts)
    weighted_contributions(d, n)
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    rng = np.random.default_rng(seed)
    values = np.full((draws, 3), np.nan)
    supported = n.sum(axis=0) > 0
    for i in range(draws):
        index = rng.integers(len(d), size=len(d))
        sample = n[index]
        if np.any(sample.sum(axis=0)[supported] == 0):
            continue
        values[i] = [item.sum() for item in weighted_contributions(d[index], sample).values()]
    return values


def gaussian_crps(mean, sd, observed):
    """Analytic CRPS for scalar Gaussian forecasts, including broadcast inputs."""
    mean, sd, observed = np.broadcast_arrays(mean, sd, observed)
    if not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError("Gaussian standard deviations must be finite and positive")
    z = (observed - mean) / sd
    cdf_term = np.vectorize(erf, otypes=[float])(z / sqrt(2))
    return sd * (z * cdf_term + sqrt(2 / pi) * np.exp(-z * z / 2) - 1 / sqrt(pi))


def gaussian_projection(mean, covariance, weights):
    """Compute mean and variance of a linear summary on supplied coordinates."""
    mean, cov, w = map(np.asarray, (mean, covariance, weights))
    if mean.ndim != 1 or w.shape != mean.shape or cov.shape != (len(mean), len(mean)):
        raise ValueError("Projection requires a vector and a matching covariance")
    if not all(np.isfinite(a).all() for a in (mean, cov, w)) or not np.allclose(cov, cov.T):
        raise ValueError("Projection requires finite inputs and symmetric covariance")
    variance = float(w @ cov @ w)
    if variance < 0:
        raise ValueError("Negative projected variance")
    return float(w @ mean), variance
