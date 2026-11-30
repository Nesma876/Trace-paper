import math
import numpy as np
import torch

HOURS = (4, 12, 24, 48)
BUDGETS = (20, 50, 100, 200)
STREAMS = (4317, 4973, 5501, 6211)


def score(paths, y, mask):
    """Frozen empirical V scores, returned as patient-local numerators."""
    result = np.zeros((len(y), len(HOURS), 3))
    for j, h in enumerate(HOURS):
        keep = mask[:, :h]
        values = paths[:, :, :h][:, keep].double()
        truth = y[:, :h][keep].double()
        k = len(paths)
        if k == 1:
            crps = (values[0] - truth).abs()
        else:
            rank = 2 * torch.arange(k, dtype=values.dtype) - k + 1
            crps = (values - truth).abs().mean(0) - rank @ values.sort(0).values / k**2
        at = 0
        for i, n in enumerate(keep.sum((1, 2)).tolist()):
            end = at + n
            if n:
                v = values[:, at:end].contiguous()
                distance = (v - truth[at:end]).norm(dim=1).mean()
                if k > 1:
                    pair = torch.cdist(v, v)
                    pair.diagonal().zero_()
                    distance -= 0.5 * pair.mean()
                result[i, j] = (float(crps[at:end].sum()), float(distance) / math.sqrt(n), n)
            at = end
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite stochastic score")
    return result


def proper_scores(paths,y,mask):
    values=paths[:,mask].double()
    target=y[mask].double()
    scores={}
    kmax=len(paths)
    # Compute one pair-distance matrix per observed trajectory, then score
    # every nested prefix without recomputing distances.
    energy=np.zeros((len(BUDGETS),))
    patients=0
    for samples,t,observed in zip(paths.transpose(0,1),y,mask):
        if not observed.any():
            continue
        a=samples[:,observed].double()
        d=torch.cdist(a,a)
        d.diagonal().zero_()
        error=(a-t[observed]).norm(dim=1)
        for i,k in enumerate(BUDGETS):
            energy[i]+=float((error[:k].mean()-.5*d[:k,:k].mean())/math.sqrt(a.shape[1]))
        patients+=1
    assert kmax==BUDGETS[-1] and patients>0
    for i,k in enumerate(BUDGETS):
        v=values[:k]
        ordered=v.sort(0).values
        rank=2*torch.arange(k,dtype=v.dtype)-k+1
        crps=(v-target).abs().mean(0)-(rank[:,None]*ordered).sum(0)/(k*k)
        lo,hi=v.quantile(v.new_tensor([.025,.975]),dim=0)
        scores[k]=dict(crps=float(crps.mean()),energy=energy[i]/patients,
                       coverage95=float(((target>=lo)&(target<=hi)).double().mean()),
                       width95=float((hi-lo).mean()))
    return scores


def aggregate(values, counts, metric):
    denominator = counts if metric == "crps" else counts > 0
    n = denominator.sum(axis=-2)
    return np.divide(values.sum(axis=-2), n, out=np.full_like(values.sum(axis=-2), np.nan), where=n > 0)
