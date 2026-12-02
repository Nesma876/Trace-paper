import numpy as np
import pytest

from trace.evaluation.matched import (
    gaussian_crps, gaussian_projection, observed_errors,
    patient_bootstrap, patient_totals, weighted_contributions,
)


def test_endpoint_prefix_and_lags_with_missing_targets():
    p = np.zeros((1, 4, 1))
    y = np.array([1.0, np.nan, 3.0, 4.0])[None, :, None]
    m = np.isfinite(y)
    for kind, lag, expected in [
        ("endpoint", 1, (4, 1)), ("prefix", 1, (8, 3)),
        ("increment", 1, (1, 1)), ("increment", 2, (2, 1)),
        ("increment", 3, (3, 1)),
    ]:
        got = observed_errors(p, y, m, horizon=4, kind=kind, lag=lag)
        assert tuple(a.item() for a in got) == expected
        alt = observed_errors(p + 1, y, m, horizon=4, kind=kind, lag=lag)
        np.testing.assert_array_equal(got[1], alt[1])
    with pytest.raises(ValueError):
        observed_errors(p, y, m, horizon=4, kind="increment", lag=4)


def test_patient_pairing_and_estimands():
    n = patient_totals([[2, 0], [1, 1], [1, 4]], ["a", "a", "b"])
    d = patient_totals([[2, 0], [1, 1], [-1, -1]], ["a", "a", "b"])
    values = weighted_contributions(d, n)
    np.testing.assert_allclose([v.sum() for v in values.values()], [.25, .3, 2 / 9])
    np.testing.assert_allclose(patient_bootstrap(n * .5, n, draws=15, seed=7), .5)


def test_gaussian_diagnostics():
    assert gaussian_crps(0., 1., 0.) == pytest.approx((np.sqrt(2) - 1) / np.sqrt(np.pi))
    assert gaussian_projection([1, 2], [[1, .5], [.5, 1]], [.5, .5]) == (1.5, .75)
