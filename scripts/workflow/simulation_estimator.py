"""Scrambled Sobol integration of the frozen target-free prior-path density."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from simulation_support import (frozen_models, log_component_density, mixture_summary,
                      select_panel, validation_data, write_rows)
from trace.models.neural_v3 import _split_latent
from validate_frozen_rssm import verified_data_root

BUDGETS = (128, 256, 512, 1024, 2048)
STREAMS = (4317, 4973, 5501, 6211)


def sobol_normals(power, dimension, seed):
    u = torch.quasirandom.SobolEngine(dimension, scramble=True, seed=seed).draw_base2(power, dtype=torch.float64)
    return torch.special.ndtri(u.clamp(2**-32, 1-2**-32)).float()


def decode_prior(model, context, innovations):
    draws, steps, latent = innovations.shape
    batch = len(context)
    h = context.new_zeros(draws*batch, model.deterministic_dim)
    z = context.new_zeros(draws*batch, latent)
    for t in range(steps):
        h = model.rnn(torch.cat((context[:, t].repeat(draws, 1), z), -1), h)
        mean, lv = _split_latent(model.prior(h))
        e = innovations[:, t, None].expand(-1, batch, -1).reshape_as(z)
        z = mean + e * (.5 * lv).exp()
    mean, lv = model.decoder(torch.cat((h, z), -1)).reshape(draws,batch,-1).chunk(2,-1)
    return mean, lv.clamp(-6, 3)


@torch.no_grad()
def run(root, out):
    data, stats = verified_data_root(root)
    patients, full = validation_data(root, data, stats)
    models = list(frozen_models(root, (17,23,31,43,59)))
    (x, y, mask), tiers, _ = select_panel(patients, full, models[0][1], 4317)
    rows, weights, groups = [], [], []
    obs = mask.numpy()
    for seed, model in models:
        scores = np.zeros((len(STREAMS),len(BUDGETS),len(x),x.shape[-1]//3))
        timings = np.zeros((len(STREAMS),len(BUDGETS)))
        for stream_index, stream in enumerate(STREAMS):
            start = time.perf_counter()
            e = sobol_normals(11, x.shape[1]*model.latent_dim, stream).reshape(2048,x.shape[1],model.latent_dim)
            ess_all, max_all = [], []
            draw_seconds = np.zeros(len(BUDGETS))
            score_seconds = np.zeros(len(BUDGETS))
            for i in range(0,len(x),8):
                s = slice(i,i+8)
                ess_block, max_block, log_parts = [], [], []
                previous = 0
                for j,k in enumerate(BUDGETS):
                    tick = time.perf_counter()
                    mu, lv = decode_prior(model,x[s],e[previous:k])
                    log_parts.append(log_component_density(mu,lv,y[s]))
                    draw_seconds[j] += time.perf_counter()-tick
                    tick = time.perf_counter()
                    nll, ess, largest = mixture_summary(torch.cat(log_parts))
                    scores[stream_index,j,s] = nll.numpy()
                    score_seconds[j] += time.perf_counter()-tick
                    ess_block.append(ess.numpy())
                    max_block.append(largest.numpy())
                    previous = k
                ess_all.append(np.stack(ess_block))
                max_all.append(np.stack(max_block))
            timings[stream_index] = draw_seconds.cumsum() + score_seconds
            for j,k in enumerate(BUDGETS):
                ess = np.concatenate(ess_all,axis=1)[j]
                largest = np.concatenate(max_all,axis=1)[j]
                for tier in (-1,0,1,2):
                    observed = obs if tier == -1 else obs & (tiers[:,0,None]==tier)
                    weights.append(dict(seed=seed,stream=stream,draws=k,density=tier,observations=int(observed.sum()),
                                        median_ess=np.median(ess[observed]),
                                        fraction_top_gt_90=np.mean(largest[observed]>.9),
                                        largest_weight=np.max(largest[observed]),
                                        nll=scores[stream_index,j][observed].mean()))
            print(f"Sobol seed {seed}, stream {stream}: {time.perf_counter()-start:.2f}s",flush=True)
        assert np.isfinite(scores).all()
        previous = None
        for j,k in enumerate(BUDGETS):
            panel = scores[:,j]
            stream_scores = panel[:,obs].mean(1)
            patient = (panel*obs).sum(-1)/obs.sum(-1)
            average = stream_scores.mean()
            rows.append(dict(seed=seed,draws=k,patients=len(x),observations=int(obs.sum()),mean_nll=average,
                             relative_change="" if previous is None else abs(average-previous)/max(1,abs(previous)),
                             mc_se=stream_scores.std(ddof=1)/2,patient_p90=np.quantile(patient,.9,axis=1).mean(),
                             failures=0,mean_compute_seconds=timings[:,j].mean()))
            previous = average
            for v,name in enumerate(stats["features"]):
                observed = obs[:,v]
                if observed.sum() >= 8:
                    groups.append(dict(seed=seed,draws=k,variable=name,observations=int(observed.sum()),
                                       mean_nll=panel[:,observed,v].mean()))
    for name, table in (("estimator_comparison",rows),("weight_diagnostics",weights),("estimator_variables",groups)):
        write_rows(out,f"R1ter_{name}.csv",table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(), args.output.resolve())
