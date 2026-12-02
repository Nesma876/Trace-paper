"""Validation-only prior-mixture convergence on a fixed, stratified panel."""
import argparse
from collections import defaultdict
import csv
import ctypes
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from rssm_predictive import prior_components
from trace.physionet2019 import internal
from trace.physionet2019.pipeline import sha
from validate_frozen_rssm import verified_data_root

HERE = Path(__file__).resolve().parent


def write_rows(output, name, rows):
    with (output / name).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validation_data(root, data_out, stats):
    with patch.multiple(internal, REPO=root, DATA_OUT=data_out), patch.object(internal, "verify", return_value=stats):
        patients = internal.load_patients("validation")
    return patients, internal.windows(patients)


def frozen_models(root, seeds):
    records = json.loads((root / "outputs/v4_internal/frozen_seed_checkpoint_manifest.json").read_text())
    for seed in seeds:
        record, = [r for r in records if r["model"] == "rssm" and r["seed"] == seed]
        path = root / "checkpoints/v4_internal" / record["checkpoint"]
        if sha(path) != record["checkpoint_hash"] or sha(internal.CONFIG_PATH) != record["config_hash"]:
            raise ValueError("Frozen model provenance mismatch")
        model = internal.make_model("rssm").eval()
        model.load_state_dict(torch.load(path, weights_only=True))
        yield seed, model


def peak_rss_mib():
    if os.name == "nt":
        counts = (ctypes.c_size_t * 9)()
        ctypes.cast(counts, ctypes.POINTER(ctypes.c_ulong))[0] = ctypes.sizeof(counts)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = ctypes.c_void_p
        memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        memory_info.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
        if not memory_info(get_process(), ctypes.byref(counts), ctypes.sizeof(counts)):
            raise ctypes.WinError()
        return counts[1] / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if os.sys.platform == "darwin" else 1024)


def log_component_density(mean, logvar, target):
    lv = logvar.double().clamp(-6, 3)
    residual = target.double() - mean.double()
    return -0.5 * (math.log(2 * math.pi) + lv + residual.square() * (-lv).exp())


def mixture_summary(log_density):
    top = log_density.amax(dim=0)
    weights = (log_density - top).exp()
    total = weights.sum(dim=0)
    return (math.log(len(log_density)) - top - total.log(),
            total.square() / weights.square().sum(dim=0), 1 / total)


def mixture_variance(mean, logvar):
    return logvar.double().exp().mean(0), mean.double().var(dim=0, unbiased=False)


def density_tier(values):
    return np.searchsorted(np.quantile(values, [1/3, 2/3]), values, side="right")


@torch.no_grad()
def select_panel(patients, full, reference, seed):
    rng = np.random.default_rng(seed)
    x, y, mask = full
    ids, start = [], 0
    for context, *_ in patients:
        n = max(len(context)-4, 0)
        eligible = np.flatnonzero(mask[start:start+n, -1].any(-1).numpy())
        if len(eligible):
            ids.append(start + rng.choice(eligible))
        start += n
    assert start == len(x)
    ctx, target, observed = x[ids], y[ids, -1], mask[ids, -1]
    mean, _ = internal.prior(reference, ctx)
    error = ((mean-target).abs()*observed).sum(-1)/observed.sum(-1)
    observed_history = ctx[..., 33:66].bool()
    both = observed_history[:, 1:] & observed_history[:, :-1]
    diffs = (ctx[:, 1:, :33]-ctx[:, :-1, :33]).abs()
    variability = [float(d[m].median()) if m.any() else 0. for d, m in zip(diffs, both)]
    tiers = np.column_stack([density_tier(a) for a in
                            (observed_history.float().mean((1, 2)).numpy(), variability, error.numpy())])
    group = defaultdict(list)
    for index, tier in enumerate(tiers):
        group[tuple(tier)].append(index)
    selected = set()
    for key in sorted(group):
        pool = group[key]
        selected.update(rng.choice(pool, size=min(5, len(pool)), replace=False).tolist())
    supplemental = 0
    for column in observed.T.numpy():
        deficit = 8 - int(column[list(selected)].sum())
        pool = sorted(set(np.flatnonzero(column)) - selected)
        if deficit > 0 and pool:
            additions = rng.choice(pool, size=min(deficit, len(pool)), replace=False).tolist()
            selected.update(additions)
            supplemental += len(additions)
    selected = sorted(selected)
    panel = [ids[i] for i in selected]
    return (x[panel], y[panel, -1], mask[panel, -1]), tiers[selected], supplemental


@torch.no_grad()
def run(root, output, extend):
    protocol = json.loads((HERE / "R1bis_mc_protocol.json").read_text())
    buds = protocol["budgets"]
    if extend:
        buds = [*buds, 2000]
    data_out, stats = verified_data_root(root)
    patients, full = validation_data(root, data_out, stats)
    models = list(frozen_models(root, protocol["training_seeds"]))
    (x, y, mask), tiers, supplemental = select_panel(patients, full, models[0][1], protocol["selection_seed"])
    print(f"MC panel: {len(x)} patients and {int(mask.sum())} targets, {supplemental} supplemental windows", flush=True)
    write_rows(output, "R1bis_mc_panel.csv", [
        dict(density=d, variability=v, error=e, patients=int(((tiers == [d, v, e]).all(1)).sum()))
        for d in range(3) for v in range(3) for e in range(3)
    ])
    reps, variables, aggregate = [], [], []
    for seed, model in models:
        metrics = defaultdict(list)
        for mc_seed in protocol["mc_seeds"]:
            start = time.perf_counter()
            generator = torch.Generator().manual_seed(mc_seed)
            parts = defaultdict(list)
            failures = defaultdict(int)
            prefix_seconds = defaultdict(float)
            for i in range(0, len(x), 8):
                s = slice(i, i+8)
                previous = 0
                components = []
                for k in buds:
                    begin = time.perf_counter()
                    mu, lv = prior_components(model, x[s], k-previous, generator=generator)
                    components.append(log_component_density(mu, lv, y[s]))
                    logs = torch.cat(components)
                    nll, ess, max_weight = mixture_summary(logs)
                    failures[k] += int((mask[s] & ~torch.isfinite(nll)).sum())
                    parts[k].append(torch.stack([nll, ess, max_weight]).numpy())
                    prefix_seconds[k] += time.perf_counter() - begin
                    previous = k
            cumulative_seconds = 0.
            for k in buds:
                cumulative_seconds += prefix_seconds[k]
                nll, ess, max_weight = np.concatenate(parts[k], axis=1)
                observed = mask.numpy() & np.isfinite(nll)
                scores = np.where(observed, nll, np.nan)
                patient = np.nansum(scores, axis=1) / observed.sum(axis=1)
                row = dict(seed=seed, mc_seed=mc_seed, draws=k, patients=len(x),
                           observations=int(observed.sum()), nll=np.nanmean(scores),
                           patient_p10=np.quantile(patient,.1), patient_p50=np.quantile(patient,.5),
                           patient_p90=np.quantile(patient,.9), patient_max=np.max(patient),
                           median_ess=np.median(ess[observed]), mean_max_weight=np.mean(max_weight[observed]),
                           near_single_component_fraction=np.mean(max_weight[observed] > .9),
                           failures=failures[k], nested_runtime_s=cumulative_seconds,
                           process_peak_rss_mib=peak_rss_mib())
                reps.append(row)
                metrics[k].append((row, scores))
            print(f"model seed {seed}, MC seed {mc_seed}, {time.perf_counter()-start:.1f}s", flush=True)
        prior = None
        for k in buds:
            rows, scores = zip(*metrics[k])
            nlls = [r["nll"] for r in rows]
            mean = np.mean(nlls)
            aggregate.append(dict(seed=seed, draws=k, patients=len(x), observations=rows[0]["observations"],
                                  mean_nll=mean, incremental_change="" if prior is None else mean-prior,
                                  mc_se=np.std(nlls, ddof=1)/np.sqrt(len(nlls)),
                                  patient_p90=np.mean([r["patient_p90"] for r in rows]),
                                  mean_median_ess=np.mean([r["median_ess"] for r in rows]),
                                  mean_fraction_weight_gt_point9=np.mean([r["near_single_component_fraction"] for r in rows]),
                                  failures=sum(r["failures"] for r in rows),
                                  runtime_s=np.mean([r["nested_runtime_s"] for r in rows]),
                                  process_peak_rss_mib=max(r["process_peak_rss_mib"] for r in rows)))
            for j, variable in enumerate(stats["features"]):
                count = int(mask[:, j].sum())
                vals = np.array([np.nanmean(a[:, j]) for a in scores]) if count else None
                variables.append(dict(seed=seed, draws=k, variable=variable, observations=count,
                                      mean_nll="" if vals is None else vals.mean(),
                                      mc_se="" if vals is None else vals.std(ddof=1)/np.sqrt(len(vals))))
            prior = mean
    for name, rows in [("convergence", aggregate), ("repetitions", reps), ("variable_diagnostics", variables)]:
        write_rows(output, f"R1bis_mc_{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extend-to-2000", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(), args.output.resolve(), args.extend_to_2000)
