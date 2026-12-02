"""Development-fitted Gaussian uncertainty around an unchanged persistence forecast."""

import numpy as np


def fit_marginal(residuals, observed, minimum=20):
    """Return SD, signed bias and support by lead and variable."""
    if residuals.shape != observed.shape or observed.ndim != 3:
        raise ValueError("Expected matching patient by lead by variable arrays")
    if observed.dtype != np.bool_ or not observed.any():
        raise ValueError("Require nonempty Boolean observation support")
    clean = np.where(observed, residuals, 0).astype(float)
    if not np.isfinite(clean).all():
        raise ValueError("Nonfinite observed residual")
    count = observed.sum(axis=0)
    sumsq = (clean**2).sum(axis=0)
    pooled = np.divide(sumsq.sum(axis=0), count.sum(axis=0),
                       out=np.full(count.shape[1], sumsq.sum() / count.sum()),
                       where=count.sum(axis=0) >= minimum)
    variance = np.divide(sumsq, count, out=np.broadcast_to(pooled, count.shape).copy(),
                         where=count >= minimum)
    bias = np.divide(clean.sum(axis=0), count, out=np.full(count.shape, np.nan),
                     where=count > 0)
    return np.maximum(variance, 1e-6)**0.5, bias, count


def joint_factors(residuals, observed, sd):
    """Cholesky factors of two regularized, missingness-attenuated Gram correlations."""
    standardized = np.where(observed, residuals, 0).astype(float) / sd

    def factor(samples):
        gram = samples.T @ samples
        norm = np.sqrt(gram.diagonal())
        product = norm[:, None] * norm
        correlation = np.divide(gram, product, out=np.zeros_like(gram), where=product > 0)
        np.fill_diagonal(correlation, 1)
        return np.linalg.cholesky(0.75 * correlation + 0.25 * np.eye(len(norm)))

    return (factor(standardized.transpose(0, 2, 1).reshape(-1, sd.shape[0])),
            factor(standardized.reshape(-1, sd.shape[1])))


def sample(center, sd, generator, draws, factors=None):
    """Generate without evaluation outcomes or their observation masks."""
    noise = generator.standard_normal((draws, *center.shape))
    if factors is not None:
        temporal, variable = factors
        noise = temporal @ noise @ variable.T
    return center + noise * sd
