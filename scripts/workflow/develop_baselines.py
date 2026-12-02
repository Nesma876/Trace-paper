"""Compute and write only aggregates from Set A development patients."""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

from probabilistic_persistence import fit_marginal, joint_factors, sample

HERE = Path(__file__).resolve().parent
from probability_scores import score, HOURS, STREAMS
from benchmark_execution import load_one
from stochastic_rollout import persistence
from validate_frozen_rssm import verified_data_root
from trace.physionet2019 import internal
from trace.physionet2019.pipeline import sha
from trace.physionet2019.schema import HEADER


def training_records(data, stats, folder, names):
    path = data / "local/trainA_audit_cache.npz"
    provenance = json.loads((data / "audit/training_audit_provenance.json").read_text())
    if (provenance["source"], provenance["split"], provenance["split_hash"],
        provenance["training_content_digest"], provenance["cache_hash"]) != (
            "A", "train", stats["split_hash"], stats["training_content_digest"], sha(path)):
        raise ValueError("Set A training audit cache provenance differs")
    with np.load(path, allow_pickle=False) as cache:
        values, lengths, features = cache["data"], cache["lengths"], cache["features"].tolist()
    if (len(lengths) != len(names) or len(lengths) != stats["fit_patient_count"]
            or np.any(lengths < 1) or lengths.sum() != provenance["hours"]
            or values.shape != (provenance["hours"], len(features)) or features != stats["features"]):
        raise ValueError("Set A training audit cache shape differs")
    columns = [HEADER.index(feature) for feature in features]
    blocks = np.split(values, lengths.cumsum()[:-1])
    for name, block in zip(names[:16], blocks[:16]):
        np.testing.assert_array_equal(internal.read_psv(folder / name)[:, columns], block)
    for block in blocks:
        if len(block) < 52:
            continue
        raw = np.full((len(block), len(HEADER)), np.nan)
        raw[:, columns] = block
        context = internal.transform_prefix(raw, stats)
        target = internal.model_values(raw, stats)
        mask = np.isfinite(target)
        target = np.where(mask, (target-stats["means"])/stats["stds"], 0).astype(np.float32)
        yield context, target, mask, None


def panels(root):
    data, stats = verified_data_root(root)
    folder = root / "data_external/physionet2019/training_setA"
    with (data / "splits/setA_patient_split.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {split: sorted(r["file_id"] for r in rows if r["split"] == split)
               for split in ("train", "validation")}
    combined = grouped["train"] + grouped["validation"]
    if (len(combined) != len(set(combined))
            or any(Path(name).name != name or not name.endswith(".psv") for name in combined)):
        raise ValueError("Invalid development split")
    rng = np.random.default_rng(4317)
    with ThreadPoolExecutor(max_workers=12) as pool:
        train = training_records(data, stats, folder, grouped["train"])
        for records in (train, pool.map(lambda n: load_one(folder / n, stats), grouped["validation"][::2]),
                        pool.map(lambda n: load_one(folder / n, stats), grouped["validation"][1::2])):
            centers, targets, masks, density = [], [], [], []
            for x, y, m, _ in records:
                if len(y) < 52:
                    continue
                t = rng.integers(3, len(y) - 48)
                centers.append(persistence(torch.from_numpy(x[t-3:t+1])[None], 48)[0].numpy())
                targets.append(y[t+1:t+49])
                masks.append(m[t+1:t+49])
                density.append(x[t-3:t+1, 33:66].mean())
            yield tuple(np.stack(value) for value in (centers, targets, masks, density))


def analytic_crps(residual, sd):
    z = torch.as_tensor(residual / sd, dtype=torch.float64)
    return sd * (z * torch.erf(z / 2**0.5) +
                 (2 / np.pi)**0.5 * torch.exp(-z.square() / 2) - np.pi**-0.5).numpy()


def write(destination, name, header, rows):
    with (destination / (name + ".csv")).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def run(root, destination, *, freeze_existing=False):
    started = time.monotonic()
    torch.set_num_threads(4)
    (fit, fit_y, fit_m, fit_density), (cal, cal_y, cal_m, _), (dev, dev_y, dev_m, dev_density) = panels(root)
    print("Development panels loaded", flush=True)
    residual = fit_y - fit
    sd, bias, count = fit_marginal(residual, fit_m)
    cm = np.broadcast_to(sd, cal.shape)[cal_m]
    cr = (cal_y - cal)[cal_m]
    scale = min((1, .5, .75, 1.25, 1.5, 2),
                key=lambda multiplier: analytic_crps(cr, cm * multiplier).mean())
    factors = joint_factors(residual, fit_m, sd)
    if freeze_existing:
        with (destination / "gaussian_persistence_parameters.csv").open(newline="") as stream:
            existing = list(csv.DictReader(stream))
        np.testing.assert_array_equal(np.asarray([float(row["moment_sd"]) for row in existing]).reshape(sd.shape), sd)
        if {float(row["scale"]) for row in existing} != {scale}:
            raise ValueError("Calibration multiplier differs from archived parameters")
        with (destination / "gaussian_joint_factors.json").open("x", encoding="utf-8") as stream:
            json.dump({"features": verified_data_root(root)[1]["features"],
                       "temporal_cholesky": factors[0].tolist(),
                       "variable_cholesky": factors[1].tolist()}, stream, indent=2)
        return

    write(destination, "residual_support_audit", "lead,variable_index,patients,fit_patients,bias",
          ((t+1, j, count[t,j], len(fit), bias[t,j]) for t,j in np.ndindex(sd.shape)))
    write(destination, "gaussian_persistence_parameters", "lead,variable_index,moment_sd,scaled_sd,scale",
          ((t+1, j, sd[t,j], sd[t,j]*scale, scale) for t,j in np.ndindex(sd.shape)))
    write(destination, "joint_baseline_diagnostics",
          "fit_patients,calibration_patients,qualification_patients,complete_fit_trajectories,min_time_eigenvalue,min_variable_eigenvalue",
          [(len(fit), len(cal), len(dev), fit_m.all(axis=(1,2)).sum(),
            *(np.linalg.eigvalsh(f @ f.T).min() for f in factors))])

    results = []
    convergence = []
    calibration = []
    density_results = []
    density_cutoffs = np.quantile(fit_density, [1/3, 2/3])
    tiers = np.searchsorted(density_cutoffs, dev_density, side="right")
    specifications = (("point", sd*0, None), ("moment", sd, None), ("scaled", sd*scale, None))
    marginal_48 = {}

    def summarize(label, s, fac):
        scores = []
        tier_totals = np.zeros((3, len(HOURS), 4))
        for stream in ((STREAMS[0],) if label == "point" else STREAMS):
            total = np.zeros((2, len(HOURS), 4))
            for start in range(0, len(dev), 16):
                if time.monotonic() - started >= 3600:
                    raise TimeoutError("Frozen development compute budget expired")
                sl = slice(start, start+16)
                rng = np.random.default_rng(np.random.SeedSequence([stream, start]))
                paths = torch.from_numpy(sample(dev[sl], s, rng, 1 if label == "point" else 200, fac))
                for idx, k in enumerate((100, 200)):
                    block = score(paths[:k], torch.from_numpy(dev_y[sl]), torch.from_numpy(dev_m[sl]))
                    total[idx, :, :3] += block.sum(axis=0)
                    total[idx, :, 3] += (block[:, :, 2] > 0).sum(axis=0)
                    if k == 200:
                        for tier in range(3):
                            local = block[tiers[sl] == tier]
                            tier_totals[tier, :, :3] += local.sum(axis=0)
                            tier_totals[tier, :, 3] += (local[..., 2] > 0).sum(axis=0)
            scores.append(total[:, :, :2] / total[:, :, (2, 3)])
        scores = np.asarray(scores)
        for ix, h in enumerate(HOURS):
            signed = (dev_y[:, :h] - dev[:, :h])[dev_m[:, :h]]
            for j, metric in enumerate(("crps", "energy")):
                coarse, fine = scores[:, :, ix, j].mean(axis=0)
                se = scores[:, 1, ix, j].std(ddof=1) / len(scores)**.5 if len(scores)>1 else 0
                results.append((label, h, metric, fine, len(dev), dev_m[:, :h].sum(), signed.mean()))
                convergence.append((label, h, metric, coarse, fine, se))
                if metric == "crps" and h == 48:
                    marginal_48[label] = fine
                for tier in range(3):
                    totals = tier_totals[tier, ix]
                    denominator = totals[j+2]
                    stratified = totals[j]/denominator if denominator else np.nan
                    density_results.append((label, h, metric, tier+1, stratified,
                                            int((tiers == tier).sum()),
                                            int(totals[2]/len(scores)), *density_cutoffs))
            if label != "point":
                width = np.broadcast_to(s, dev.shape)[:, :h][dev_m[:, :h]]
                for level in (.5, .8, .9, .95):
                    half = NormalDist().inv_cdf((1+level)/2)*width
                    calibration.append((label, h, level, (abs(signed) <= half).mean(), 2*half.mean()))
        print(label, "evaluated", flush=True)

    for spec in specifications:
        summarize(*spec)
    winner = "scaled" if marginal_48["scaled"] < marginal_48["moment"] else "moment"
    summarize("correlated", sd * (scale if winner == "scaled" else 1), factors)
    write(destination, "probabilistic_baseline_development_results", "reference,horizon,metric,score,panel_patients,cells,bias", results)
    write(destination, "probabilistic_baseline_convergence", "reference,horizon,metric,score_100,score_200,stream_se", convergence)
    write(destination, "baseline_calibration_sharpness", "reference,horizon,nominal,coverage,width", calibration)
    write(destination, "baseline_density_sensitivity",
          "reference,horizon,metric,context_density_tier,score,panel_patients,cells,fit_lower_cutoff,fit_upper_cutoff",
          density_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("research_root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--freeze-existing", action="store_true")
    args = parser.parse_args()
    run(args.research_root.resolve(), args.destination.resolve(), freeze_existing=args.freeze_existing)
