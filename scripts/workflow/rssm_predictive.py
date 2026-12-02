"""Revision-only scoring for the frozen RSSM's target-free prior process."""
import math

import torch

from trace.models.neural_v3 import _split_latent


@torch.no_grad()
def prior_components(model, context, draws, *, generator):
    """Sample the entire latent path for each fixed input window."""
    if draws < 1 or context.shape[1] < 1:
        raise ValueError("At least one draw and context row are required")
    batch = len(context)
    h = context.new_zeros(draws * batch, model.deterministic_dim)
    z = context.new_zeros(draws * batch, model.latent_dim)
    for row in context.unbind(dim=1):
        inputs = row.repeat(draws, 1)
        h = model.rnn(torch.cat([inputs, z], dim=-1), h)
        mean, logvar = _split_latent(model.prior(h))
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype,
                            generator=generator)
        z = mean + noise * torch.exp(0.5 * logvar)
    raw = model.decoder(torch.cat([h, z], dim=-1)).reshape(draws, batch, -1)
    mean, logvar = raw.chunk(2, dim=-1)
    return mean, logvar.clamp(-6, 3)


def marginal_nll_sum(mean, logvar, target, mask):
    """Return summed scalar marginal log scores and observed-target count."""
    if (mean.ndim != target.ndim + 1 or mean.shape[0] == 0
            or mean.shape != logvar.shape or mean.shape[1:] != target.shape
            or mask.shape != target.shape):
        raise ValueError("Expected aligned draw, prediction and target shapes")
    observed = mask.bool() & torch.isfinite(target)
    residual = target[observed].double() - mean[:, observed].double()
    lv = logvar[:, observed].double().clamp(-6, 3)
    log_density = -0.5 * (math.log(2 * math.pi) + lv + residual.square() * (-lv).exp())
    if not torch.isfinite(log_density).all():
        raise FloatingPointError("Nonfinite component log density at an observed target")
    return (math.log(mean.shape[0]) - torch.logsumexp(log_density, dim=0)).sum(), int(observed.sum())
