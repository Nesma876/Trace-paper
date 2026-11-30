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


def fit_development_reference(residuals, observed, calibration_residuals, calibration_observed):
    """Fit with aligned training and disjoint calibration arrays; caller enforces split membership."""
    import torch

    sd, bias, count = fit_marginal(residuals, observed)
    if (calibration_residuals.shape != calibration_observed.shape
            or calibration_residuals.ndim != 3 or calibration_residuals.shape[1:] != sd.shape
            or calibration_observed.dtype != np.bool_ or not calibration_observed.any()):
        raise ValueError("Expected nonempty calibration residuals on the training coordinate grid")
    error = torch.as_tensor(calibration_residuals[calibration_observed], dtype=torch.float64)
    if not torch.isfinite(error).all():
        raise ValueError("Nonfinite observed calibration residual")
    base_sd = torch.as_tensor(np.broadcast_to(sd, calibration_residuals.shape)[calibration_observed])
    def criterion(scale):
        spread = base_sd * scale
        z = error / spread
        return float((spread * (z * torch.erf(z / 2**0.5)
                    + (2 / np.pi)**0.5 * torch.exp(-z.square()/2) - np.pi**-0.5)).mean())
    multiplier = min((1, .5, .75, 1.25, 1.5, 2), key=criterion)
    return sd, bias, count, multiplier, joint_factors(residuals, observed, sd)
