"""Matched R10/R11 endpoint and change sufficient statistics."""
import numpy as np


HORIZONS = (12, 24, 48)


def patient_statistics(prediction, target, observed, patient_index, patient_count):
    """Output patient by horizon by variable by endpoint/pair sum and count."""
    prediction, target, observed, owner = map(np.asarray, (prediction, target, observed, patient_index))
    if (prediction.shape != target.shape or target.shape != observed.shape
            or target.ndim != 3 or target.shape[1] != 48 or observed.dtype != np.bool_
            or owner.shape != (len(target),) or owner.dtype.kind not in "iu"
            or np.any(owner < 0) or np.any(owner >= patient_count)):
        raise ValueError("Invalid aligned prediction, observation or patient index")
    if not np.isfinite(prediction[observed]).all() or not np.isfinite(target[observed]).all():
        raise ValueError("Nonfinite observed prediction or target")
    change_mask = observed[:, 1:] & observed[:, :-1]
    error = np.abs(np.diff(prediction, axis=1)-np.diff(target, axis=1))
    out = np.zeros((patient_count, len(HORIZONS), target.shape[2], 4))
    for j, horizon in enumerate(HORIZONS):
        at = horizon-1
        np.add.at(out[:, j, :, 0], owner,
                  np.where(observed[:, at], np.abs(prediction[:, at]-target[:, at]), 0.))
        np.add.at(out[:, j, :, 1], owner, observed[:, at])
        np.add.at(out[:, j, :, 2], owner, np.where(change_mask[:, :at], error[:, :at], 0.).sum(1))
        np.add.at(out[:, j, :, 3], owner, change_mask[:, :at].sum(1))
    return out


def matching_support(candidate, reference):
    """Expected seed-by-patient statistics use the same patient order verified upstream."""
    if (candidate.ndim != 5 or candidate.shape[1:] != reference.shape
            or not np.all(candidate[..., 1::2] == reference[None, ..., 1::2])):
        raise ValueError("Candidate and reference support differs")


def aggregate(values, *, minimum=100):
    """Summarize one horizon and metric from patient by variable by error/count."""
    totals = values.sum(axis=0)
    keep = totals[:, 1] >= minimum
    supported = values[:, keep]
    denominator = supported[..., 1].sum(axis=1)
    use = denominator > 0
    if not use.any():
        raise ValueError("No supported observations")
    return {
        "variable_macro": float((totals[keep, 0]/totals[keep, 1]).mean()),
        "observation_weighted": float(supported[..., 0].sum()/denominator.sum()),
        "patient_balanced": float((supported[use, :, 0].sum(axis=1) / denominator[use]).mean()),
        "supported_variables": np.flatnonzero(keep),
        "per_variable": totals[keep, 0]/totals[keep, 1],
    }


def paired_macro(candidate, reference, *, draws, seed=4317, minimum=100, resample_seeds=True):
    """Return effects for one metric/horizon with patient pairing and optional seed resampling.

    Input shapes are seeds x patients x variables x [error,count] and its seed-free point reference.
    """
    if candidate.ndim != 4 or candidate.shape[1:] != reference.shape or candidate.shape[-1] != 2:
        raise ValueError("Unexpected contrast shape")
    if not np.all(candidate[..., 1] == reference[None, ..., 1]):
        raise ValueError("Unequal observed support")
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all() or min(draws, minimum) < 1:
        raise ValueError("Invalid finite sufficient statistics or resampling budget")
    rng = np.random.default_rng(seed)
    fitted, patients = candidate.shape[:2]
    if not fitted or not patients:
        raise ValueError("Empty seed or patient support")
    eligible = reference[..., 1].sum(axis=0) >= minimum
    result = np.empty(draws)
    # Bounded batches keep the bootstrap independent of downstream panel size.
    for i in range(draws):
        pt = rng.integers(patients, size=patients)
        sd = rng.integers(fitted, size=fitted) if resample_seeds else np.arange(fitted)
        # Keep the fixed eligible variable family defined by original support.
        a = candidate[sd][:, pt][:, :, eligible].sum(axis=1)
        b = reference[pt][:, eligible].sum(axis=0)
        if not len(b) or np.any(b[:, 1] == 0):
            result[i] = np.nan
        else:
            result[i] = (a[..., 0]/a[..., 1]).mean() - (b[:, 0]/b[:, 1]).mean()
    return result
