"""Synthetic example only. No clinical observations or fitted models."""
import numpy as np

from trace.evaluation.matched import observed_errors, patient_totals, weighted_contributions

targets = np.array([[[1.0], [2.0], [3.0]], [[0.0], [np.nan], [1.0]]])
observed = np.isfinite(targets)
persistence = np.broadcast_to(targets[:, :1], targets.shape)
alternative = persistence + np.array([0.0, 0.5, 1.0])[None, :, None]
patient = np.array([0, 1])
for kind in ("endpoint", "prefix", "increment"):
    a, n = observed_errors(alternative, targets, observed, horizon=3, kind=kind)
    b, support = observed_errors(persistence, targets, observed, horizon=3, kind=kind)
    np.testing.assert_array_equal(n, support)
    parts = weighted_contributions(patient_totals(a - b, patient), patient_totals(n, patient))
    print("synthetic", kind, {name: float(values.sum()) for name, values in parts.items()})
