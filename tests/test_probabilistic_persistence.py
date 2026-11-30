import numpy as np
import torch

from trace.physionet2019.matched_score_support import paired_bootstrap, score_terms
from trace.physionet2019.probabilistic_persistence import fit_development_reference, sample
from trace.physionet2019.proper_scores import score


def test_gaussian_persistence_development_fit():
    data = np.array([[[2., np.nan], [1., 2.]], [[0., np.nan], [-1., 4.]]])
    observed = np.isfinite(data)
    sd, bias, count, scale, factors = fit_development_reference(data, observed, -data, observed)
    assert np.isfinite(sd).all() and np.isnan(bias[0, 1]) and count[0, 1] == 0
    assert scale in (1, .5, .75, 1.25, 1.5, 2)
    for f in factors:
        assert np.linalg.eigvalsh(f @ f.T).min() >= .25 - 1e-12
    center = np.full((2, 2, 2), 3.)
    draws = sample(center, sd, np.random.default_rng(2), 10000, factors)
    np.testing.assert_allclose(draws.mean(0), center, atol=.08)


def test_score_components_and_paired_bootstrap():
    y = torch.ones((2, 48, 2))
    m = torch.ones_like(y, dtype=torch.bool)
    paths = torch.zeros((1, *y.shape))
    terms = score_terms(paths, y, m)
    np.testing.assert_allclose(terms[:, [0, 2, 4]], score(paths, y, m)[:, -1])
    counts = np.array([1, 2, 4])
    baseline = counts * 2
    draws = paired_bootstrap(np.stack([baseline + counts] * 5), baseline, counts, draws=2000, seed=17)
    np.testing.assert_allclose(draws, 1)
