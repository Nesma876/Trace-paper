"""Horizon-specific sensitivity for the already frozen R10 direct GRU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_common48 import (
    H, HORIZONS, aggregate, bound_paths, frozen_models, load_one,
    matching_support, paired, patient_statistics, save_json, sha,
)
from protected_storage import protected_root


@torch.no_grad()
def accumulate(paths, stats, flow, models):
    result = np.zeros((len(models), len(paths), len(HORIZONS), 33, 4))
    pending = []
    size = 0

    def consume():
        contexts, target, mask, owners, available = map(np.concatenate, zip(*pending))
        ids, inverse = np.unique(owners, return_inverse=True)
        for k, (model, _) in enumerate(models):
            forecast = model(torch.from_numpy(contexts))[0].numpy()
            # Origins with shorter follow-up enter only the horizons they can support.
            for j, horizon in enumerate(HORIZONS):
                use = available >= horizon
                if use.any():
                    values = patient_statistics(forecast[use], target[use], mask[use],
                                                inverse[use], len(ids))
                    result[k, ids, j] += values[:, j]
        pending.clear()

    active = np.flatnonzero(flow[:, 0])
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (x, y, mask, _) in zip(active, pool.map(lambda i: load_one(paths[i], stats), active)):
            origins = np.arange(3, len(y) - HORIZONS[0])
            available = len(y) - origins - 1
            if tuple((available >= h).sum() for h in HORIZONS) != tuple(flow[i]):
                raise ValueError("Frozen origin count differs")
            future = origins[:, None] + np.arange(1, 49)
            inside = future < len(y)
            future = future.clip(max=len(y) - 1)
            pending.append((x[origins[:, None] + np.arange(-3, 1)], y[future],
                            mask[future] & inside[:, :, None], np.full(len(origins), i), available))
            size += len(origins)
            if size >= 512:
                consume()
                size = 0
    if pending:
        consume()
    return result


def run(source, root, digest):
    torch.set_num_threads(4)
    previous = root / "r10-common48-evaluation-contract-v3.json"
    frozen = json.loads(previous.read_text(encoding="utf-8"))
    models = frozen_models(root, digest)["direct48"]
    archive, paths, stats = bound_paths(source)
    if ([entry for _, entry in models] != frozen["selected_fits"]["direct48"]
            or sha(archive / "execution.json") != frozen["archive_execution_sha256"]):
        raise ValueError("Frozen checkpoint or provenance mismatch")

    receipt = root / "r14-horizon-direct-contract.json"
    contract = dict(r10_sha256=sha(previous), code_sha256=sha(Path(__file__)),
                    operator_sha256=sha(Path(__file__).with_name("evaluate_common48.py")),
                    estimand="Direct minus point persistence on horizon-specific R14 observed support",
                    support_minimum=100, draws=2000, horizon=list(HORIZONS),
                    alpha=.05, status="post-hoc sensitivity with pointwise intervals")
    if receipt.exists():
        if json.loads(receipt.read_text()) != contract:
            raise ValueError("R14 direct sensitivity contract changed")
    else:
        save_json(receipt, contract)
    for part in ("internal", "external"):
        final = root / f"r14-horizon-direct-{part}.json"
        if final.exists():
            if json.loads(final.read_text())["contract_sha256"] != sha(receipt):
                raise ValueError("Existing R14 result contract changed")
            continue
        with np.load(archive / part / "persistence.npz", allow_pickle=False) as data:
            reference = data["statistics"][0, H].transpose(1, 0, 2, 3)[..., [1, 0, 3, 2]]
            flow = data["flows"][0, H].T
        values = accumulate(paths[part], stats, flow, models)
        matching_support(values, reference)
        rows = []
        for j, horizon in enumerate(HORIZONS):
            include = flow[:, j] > 0
            keep = reference[include, j, :, 1].sum(0) >= 100
            for metric, columns in (("state", slice(0, 2)), ("dynamic", slice(2, 4))):
                base = reference[include, j][:, keep, columns]
                method = values[:, include, j][:, :, keep, columns]
                score = np.mean([aggregate(seed)["variable_macro"] for seed in method])
                baseline = aggregate(base)["variable_macro"]
                draws = paired(method, base, draws=2000, minimum=100, seed_resample=True)
                finite = draws[np.isfinite(draws)]
                interval = np.quantile(finite, [.025, .975])
                rows.append(dict(partition=part, model="direct48", horizon=horizon, metric=metric,
                                 patients=int(include.sum()), origins=int(flow[include, j].sum()),
                                 macro=float(score), persistence=baseline, difference=float(score - baseline),
                                 ci_low=float(interval[0]), ci_high=float(interval[1]), finite_draws=len(finite)))
        save_json(final, dict(contract_sha256=sha(receipt), rows=rows))
        print("R14 direct horizon-specific", part, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--allowed-sid", action="append", default=[])
    parser.add_argument("--manifest-sha", required=True)
    args = parser.parse_args()
    root = protected_root(args.root, authorized=args.authorized, allowed_sids=args.allowed_sid,
                          minimum_free_bytes=15 * 1024**3)
    run(args.source.resolve(), root, args.manifest_sha)
