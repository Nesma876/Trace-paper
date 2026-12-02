"""Point baselines with explicitly observed history and development-only fitting."""
import numpy as np


def observed_last(values, observed, fallback):
    keep = observed & np.isfinite(values)
    last = np.full(values.shape[1], -1, dtype=int)
    indices = np.nonzero(keep)
    np.maximum.at(last, indices[1], indices[0])
    result = np.broadcast_to(np.asarray(fallback, dtype=float), last.shape).copy()
    available = last >= 0
    result[available] = values[last[available], np.flatnonzero(available)]
    return result


def mean_with_fallback(values, observed, fallback, minimum):
    keep = observed & np.isfinite(values)
    count = keep.sum(axis=0)
    return np.divide(np.where(keep, values, 0).sum(axis=0), count,
                     out=fallback.copy(), where=count >= minimum)


def reference_forecast(history, observed, leads, *, variant, damping=0., fallback=0.):
    """The final row is the origin. No future measurements enter this interface."""
    history, observed, leads = map(np.asarray, (history, observed, leads))
    if (history.ndim != 2 or history.shape != observed.shape or observed.dtype != np.bool_
            or leads.ndim != 1 or not len(leads) or not np.isfinite(leads).all()
            or np.any(leads <= 0)):
        raise ValueError("Expected hourly history, Boolean mask and positive leads")
    last = observed_last(history, observed, fallback)
    if variant == "rolling4":
        result = mean_with_fallback(history[-4:], observed[-4:], last, 1)
    elif variant == "damped":
        if not np.isfinite(damping) or damping < 0:
            raise ValueError("Damping must be finite and nonnegative")
        if damping > 0:
            mean = mean_with_fallback(history, observed, last, 2)
            return last + (-np.expm1(-damping * leads[:, None])) * (mean-last)
        result = last
    elif variant == "persistence":
        result = last
    else:
        raise ValueError("Unknown point reference")
    return np.broadcast_to(result, (len(leads), len(last))).copy()


DAMPING_GRID = (0., .01, .025, .05, .1, .2)


def select_damping(development_origins, *, source, split):
    """Stream observed endpoint sums at 48 hours and select by variable MacroMAE."""
    if (source, split) != ("A", "validation"):
        raise ValueError("Damping selection requires Set A validation")
    sums = counts = None
    for history, observed, endpoint, endpoint_mask in development_origins:
        valid = endpoint_mask & np.isfinite(endpoint)
        errors = np.stack([
            np.where(valid, np.abs(reference_forecast(history, observed, [48],
                         variant="damped", damping=rate)[0] - endpoint), 0.)
            for rate in DAMPING_GRID
        ])
        if sums is None:
            sums, counts = np.zeros_like(errors), np.zeros_like(valid, dtype=int)
        sums += errors
        counts += valid
    if counts is None or not np.any(counts >= 100):
        raise ValueError("No development variable reaches the 100-endpoint support threshold")
    use = counts >= 100
    return DAMPING_GRID[int(np.argmin((sums[:, use]/counts[use]).mean(axis=1)))]
