import torch
from trace.models.neural_v3 import _split_latent
from . import internal


def persistence(x, horizon):
    """Last training-normalized carried value. Elapsed −1 denotes training-mean fallback."""
    dim = x.shape[-1]//3
    last = x[:, -1]
    values = torch.where(last[:, 2*dim:] >= 0, last[:, :dim], 0)
    return values[:, None].expand(-1,horizon,-1)

def gaussian(model, x):
    if hasattr(model,"predict"):
        return tuple(torch.as_tensor(a.copy()) for a in model.predict(x[:, -1].numpy()))
    return internal.prior(model,x)

@torch.no_grad()
def trajectories(name, model, context, horizon, *, draws=None, generator=None):
    if draws is None:
        x = context
    else:
        x = context.repeat(draws,1,1)
    result = []
    for _ in range(horizon):
        if draws is not None and name == "rssm":
            # Each particle samples its own prior path over the current window.
            h = x.new_zeros(len(x),model.deterministic_dim)
            z = x.new_zeros(len(x),model.latent_dim)
            for row in x.unbind(1):
                h = model.rnn(torch.cat((row,z),-1),h)
                pm, pl = _split_latent(model.prior(h))
                z = pm + (.5*pl).exp()*torch.randn(pm.shape,generator=generator)
            mu, lv = model.decoder(torch.cat((h,z),-1)).chunk(2,-1)
            lv = lv.clamp(-6,3)
        else:
            mu, lv = gaussian(model,x)
        y = mu if draws is None else mu + (.5*lv).exp()*torch.randn(mu.shape,generator=generator,dtype=mu.dtype)
        result.append(y)
        row = internal.generated_row(y,x[:, -1])
        x = torch.cat((x[:, 1:],row[:, None]),1)
    answer = torch.stack(result,1)
    return answer if draws is None else answer.reshape(draws,len(context),horizon,-1)
