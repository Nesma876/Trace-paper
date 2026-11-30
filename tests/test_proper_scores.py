"""Numerical regression fixtures for the frozen probabilistic estimands."""
import numpy as np
import torch

from trace.physionet2019.proper_scores import proper_scores
from trace.physionet2019.proper_scores import score
from trace.physionet2019.proper_scores import aggregate


def test_masked_proper_scores_match_development_scoring():
    rng = torch.Generator().manual_seed(13)
    paths = torch.randn(200, 3, 4, 2, generator=rng)
    truth = torch.randn(3, 4, 2, generator=rng)
    mask = torch.tensor([[[True, True], [False, True], [False, False], [True, False]],
                         [[True, False], [False, False], [False, False], [False, False]],
                         [[False, False], [False, False], [False, False], [False, False]]])
    actual = score(paths, truth, mask)[:, 0]
    qualified = proper_scores(paths, truth, mask)[200]
    np.testing.assert_allclose(actual[:, 0].sum()/actual[:, 2].sum(), qualified["crps"])
    np.testing.assert_allclose(actual[:2, 1].mean(), qualified["energy"])
    np.testing.assert_array_equal(actual[2], 0)
    point = score(paths[:1], truth, mask)[:, 0]
    for i in (0, 1):
        residuals = (paths[0, i]-truth[i])[mask[i]].double().numpy()
        np.testing.assert_allclose(point[i], [np.abs(residuals).sum(),
            np.sqrt(np.mean(residuals**2)), len(residuals)], rtol=1e-7)


def test_patient_and_cell_aggregation_are_distinct():
    values = np.array([[2.], [4.], [0.]])
    n = np.array([[1.], [4.], [0.]])
    np.testing.assert_array_equal(aggregate(values, n, "crps"), [1.2])
    np.testing.assert_array_equal(aggregate(values, n, "energy"), [3.])
