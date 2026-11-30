from itertools import combinations
import numpy as np
from .proper_scores import aggregate, HOURS, STREAMS

PARTITIONS = ("internal", "external")
MODELS = ("linear_ar", "gru", "transformer", "rssm")
BASE = "persistence"
ALL = (*MODELS, BASE)
SEEDS = (17, 23, 31, 43, 59)
METRICS = ("crps", "energy")
DRAWS = 200
BOOTSTRAPS = 2000

def paired_probabilistic_scores(inputs):
    results, contrasts = [], []
    for part in PARTITIONS:
        grid, n, eligible = inputs[part]
        rng = np.random.default_rng(4317)
        patients = rng.integers(0, len(n), (BOOTSTRAPS, len(n)))
        seeds = rng.integers(0, len(SEEDS), (BOOTSTRAPS, len(SEEDS)))
        for ix, metric in enumerate(METRICS):
            points, streams, boot, seed_mc = {}, {}, {}, {}
            for model in ALL:
                values = grid[model][..., ix]
                fits = aggregate(values, n, metric)
                streams[model] = fits.mean(0)
                seed_mc[model] = fits.std(axis=1, ddof=1).max(0) / np.sqrt(len(STREAMS))
                points[model] = streams[model].mean(0)
                average = values.mean(1)
                sampled = average[seeds[:, :, None], patients[:, None, :]]
                boot[model] = aggregate(sampled, n[patients][:, None, :, :], metric).mean(1)
            for j, h in enumerate(HOURS):
                meta = dict(partition=part, horizon=h, metric=metric, eligible_population=eligible,
                            selected_patients=len(n), contributing_patients=int((n[:, j]>0).sum()),
                            observed_cells=int(n[:, j].sum()), scope="one uniform common-48 origin per sampled patient")
                for model in ALL:
                    individual = boot[model][:, j]
                    finite = individual[np.isfinite(individual)]
                    lo, hi = np.quantile(finite, [.025, .975])
                    estimates = streams[model][:, j]
                    results.append(dict(**meta, model=model, score=points[model][j], ci_low=lo,
                                        ci_high=hi, finite=len(finite),
                                        mc_between_stream_sd=estimates.std(ddof=1),
                                        mc_se=estimates.std(ddof=1)/np.sqrt(len(STREAMS)),
                                        max_seed_mc_se=seed_mc[model][j],
                                        training_seed_labels=0 if model==BASE else len(SEEDS),
                                        streams=0 if model==BASE else len(STREAMS),
                                        paths_per_stream=1 if model==BASE else DRAWS,
                                        family="exploratory point-mass reference" if model==BASE else "development-qualified"))
                for model, reference in combinations(ALL, 2):
                    diff = boot[model][:, j]-boot[reference][:, j]
                    finite = diff[np.isfinite(diff)]
                    lo, hi = np.quantile(finite, [.025, .975])
                    mc = streams[model][:, j]-streams[reference][:, j]
                    contrasts.append(dict(**meta, model=model, reference=reference,
                                          model_score=points[model][j], reference_score=points[reference][j],
                                          difference=points[model][j]-points[reference][j], ci_low=lo, ci_high=hi,
                                          finite=len(finite), attempted=BOOTSTRAPS,
                                          paired_mc_se=mc.std(ddof=1)/np.sqrt(len(STREAMS)),
                                          family="exploratory point-mass reference" if reference==BASE else
                                          "exploratory learned-model pointwise comparison"))
    return results, contrasts
