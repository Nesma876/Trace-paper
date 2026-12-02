"""Summarize expanded R13 stochastic scoring receipts without reading clinical inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    reference = read(root / "r13-reference-contract.json")
    contract = read(root / "r13-gru-contract.json")
    rows = []
    for part in ("internal", "external"):
        fits = [read(root / f"r13-gru-{part}-{seed}-aggregate.json") for seed in contract["seeds"]]
        levels = fits[0]["levels"]
        for fit in fits:
            if [r["stream"] for r in fit["streams"]] != reference["streams"] or fit["levels"] != levels:
                raise ValueError(f"Inconsistent stochastic streams or interval levels in {part}")
        scores = np.asarray([[s["scores"] for s in f["streams"]] for f in fits])
        coverage = np.asarray([[s["coverage"] for s in f["streams"]] for f in fits])
        width = np.asarray([[s["width"] for s in f["streams"]] for f in fits])
        pit = np.asarray([[s["pit_deciles"] for s in f["streams"]] for f in fits]).sum((0, 1))
        counts = np.asarray([[s["observed_counts"] for s in f["streams"]] for f in fits])
        if not (counts == counts[0, 0]).all():
            raise ValueError(f"Observed-cell support varies across forecasts in {part}")
        mean = scores.mean((0, 1))
        stream_se = scores.mean(0).std(0, ddof=1) / np.sqrt(scores.shape[1])
        seed_sd = scores.mean(1).std(0, ddof=1)
        for i, h in enumerate(reference["horizons"]):
            row = dict(partition=part, patients=reference["size_per_system"], horizon=h,
                       observed_cells=int(counts[0, 0, i]), crps=mean[i, 0], energy=mean[i, 1],
                       crps_mc_se=stream_se[i, 0], energy_mc_se=stream_se[i, 1],
                       crps_seed_sd=seed_sd[i, 0], energy_seed_sd=seed_sd[i, 1])
            for j, level in enumerate(levels):
                label = str(round(level * 100))
                row[f"coverage_{label}"] = coverage[:, :, i, j].mean()
                row[f"width_{label}"] = width[:, :, i, j].mean()
            for j, count in enumerate(pit[i], 1):
                row[f"pit_bin_{j}"] = count / pit[i].sum()
            rows.append(row)
    write(out / "R13_HISTORICAL_GRU_EXPANDED.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protected_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    run(args.protected_root, args.output_directory)
