"""Bounded GRU training stage with independent selection criteria and resumable fits.

The synthetic entry point has no clinical I/O. The protected entry point requires
a bound Set A development manifest and passes the storage gate before reading arrays.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from clinical_manifest import bound_file, load_manifest, sha, shared_budget
from objective_alignment import DirectGRU, historical_gru, objective, recursive_forecast
from protected_storage import protected_root
from trace.physionet2019.scoring import masked_training_nll


VARIANTS = ("control1", "recursive6", "recursive12", "direct48")
SEEDS = (17, 23, 31)


def validate_arrays(x, y, mask):
    if (x.ndim != 3 or x.shape[1:] != (4, 99) or y.shape != (len(x), 48, 33)
            or mask.shape != y.shape or mask.dtype != torch.bool or not len(x)):
        raise ValueError("Invalid aligned four-row and 48-hour arrays")
    if not torch.isfinite(x).all() or not torch.isfinite(y[mask]).all() or not mask.any():
        raise ValueError("Nonfinite context or missing validation support")


@torch.no_grad()
def validation_scores(model, variant, data, batch_size, minimum_support):
    model.eval()
    errors = torch.zeros(33, dtype=torch.float64)
    counts = torch.zeros(33, dtype=torch.int64)
    nll_sum = nll_count = 0
    x, y, mask = data
    for start in range(0, len(x), batch_size):
        ctx, target, observed = (item[start:start+batch_size] for item in data)
        mu, lv = model(ctx) if variant == "direct48" else recursive_forecast(model, ctx, 48)
        endpoint = observed[:, -1]
        errors += torch.where(endpoint, (mu[:, -1]-target[:, -1]).abs(), 0).double().sum(0)
        counts += endpoint.sum(0)
        n = int(observed[:, 0].sum())
        if n:
            nll_sum += float(masked_training_nll(mu[:, 0], lv[:, 0], target[:, 0], observed[:, 0])) * n
            nll_count += n
    use = counts >= minimum_support
    if not use.any() or not nll_count:
        raise ValueError("No validation support for both checkpoint criteria")
    out = {"rollout_macro_mae": float((errors[use]/counts[use]).mean()),
           "one_step_nll": nll_sum/nll_count}
    if not all(np.isfinite(v) for v in out.values()):
        raise FloatingPointError("Nonfinite checkpoint criterion")
    return out


def atomic_checkpoint(record, path):
    temporary = path.with_suffix(".partial")
    torch.save(record, temporary)
    temporary.replace(path)


def fit(train, validation, destination, *, variant, seed, updates, batch_size, cadence,
        minimum_support, identity, interrupt_at=None):
    if variant not in VARIANTS or seed not in SEEDS or min(updates, batch_size, cadence, minimum_support) < 1:
        raise ValueError("Invalid training design")
    for item in (train, validation):
        validate_arrays(*item)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = DirectGRU() if variant == "direct48" else historical_gru()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    contract = dict(variant=variant, seed=seed, updates=updates, batch_size=batch_size,
                    cadence=cadence, minimum_support=minimum_support, identity=identity)
    state_path = destination / "resume.pt"
    best, history, completed = {}, [], 0
    if state_path.exists():
        checkpoint = torch.load(state_path, weights_only=True, map_location="cpu")
        if checkpoint["contract"] != contract:
            raise ValueError("Resume contract mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["sample_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        completed, best, history = (checkpoint[k] for k in ("completed", "best", "history"))
    elapsed_updates = 0.
    for step in range(completed + 1, updates + 1):
        started = perf_counter()
        ids = torch.randint(len(train[0]), (batch_size,), generator=generator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, variant, *(item[ids] for item in train))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        elapsed_updates += perf_counter() - started
        if step % cadence == 0 or step == updates:
            check_start = perf_counter()
            scores = validation_scores(model, variant, validation, batch_size, minimum_support)
            history.append({"step": step, "training_loss": float(loss.detach()), **scores})
            timing = {"update_seconds_in_segment": elapsed_updates,
                      "last_validation_seconds": perf_counter()-check_start}
            criteria = scores if variant == "control1" else {"rollout_macro_mae": scores["rollout_macro_mae"]}
            for name, value in criteria.items():
                if name not in best or value < best[name]["score"]:
                    best[name] = {"step": step, "score": value,
                                  "model": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            atomic_checkpoint(dict(contract=contract, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   sample_rng=generator.get_state(), torch_rng=torch.get_rng_state(),
                                   completed=step, best=best, history=history, timing=timing), state_path)
            if interrupt_at == step:
                break
    return history, best


def bind_development(root, filename, expected_manifest_sha):
    manifest = load_manifest(root, filename, expected_manifest_sha, stage="r10_development")
    if set(manifest["inputs"]) != {"train", "checkpoint_validation"}:
        raise ValueError("Invalid development input set")
    code_files = (Path(__file__), Path(__file__).with_name("objective_alignment.py"),
                  Path(__file__).with_name("clinical_manifest.py"))
    for item in code_files:
        if manifest["code_sha256"].get(item.name) != sha(item):
            raise ValueError("Training implementation digest mismatch")
    budget = shared_budget(manifest["budget"])
    arrays = []
    patient_ids = []
    for key, split in (("train", "train"), ("checkpoint_validation", "validation")):
        item = manifest["inputs"][key]
        if (item["system"], item["split"]) != ("A", split):
            raise ValueError("Only Set A development data may enter training")
        data_path = bound_file(root, item["filename"], item["sha256"])
        with np.load(data_path, allow_pickle=False) as archive:
            arrays.append(tuple(torch.from_numpy(archive[k]) for k in ("x", "y", "mask")))
            patients, origins = archive["patient"], archive["origin"]
            if (patients.ndim != 1 or origins.ndim != 1
                    or len(patients) != len(origins) or len(patients) != len(arrays[-1][0])):
                raise ValueError("Ordered origin receipt length mismatch")
            if len(set(zip(patients.tolist(), origins.tolist()))) != len(patients):
                raise ValueError("Duplicate patient-origin keys")
            key_digest = hashlib.sha256()
            for column in (patients, origins):
                key_digest.update(np.ascontiguousarray(column).tobytes())
            if key_digest.hexdigest() != item["ordered_keys_sha256"]:
                raise ValueError("Ordered origin digest mismatch")
            patient_ids.append(set(patients.tolist()))
    if patient_ids[0] & patient_ids[1]:
        raise ValueError("Development train and validation patients overlap")
    return arrays, budget


def smoke():
    torch.set_num_threads(2)
    x = torch.zeros(4, 4, 99)
    x[..., 0] = torch.arange(4.) / 10
    x[..., 33] = 1
    y = torch.zeros(4, 48, 33)
    y[..., 0] = torch.arange(4, 52) / 10
    m = torch.zeros_like(y, dtype=torch.bool)
    m[..., 0] = True
    args = dict(seed=17, updates=3, batch_size=2, cadence=1, minimum_support=1, identity="synthetic")
    with tempfile.TemporaryDirectory(prefix="trace-synthetic-") as directory:
        root = Path(directory)
        for variant in VARIANTS:
            dest = root/variant
            dest.mkdir()
            first, _ = fit((x,y,m), (x,y,m), dest, variant=variant, interrupt_at=1, **args)
            history, best = fit((x,y,m), (x,y,m), dest, variant=variant, **args)
            fresh = root/(variant+"_fresh")
            fresh.mkdir()
            expected, expected_best = fit((x,y,m), (x,y,m), fresh, variant=variant, **args)
            if len(first) != 1 or history != expected or best.keys() != expected_best.keys():
                raise RuntimeError("Resume did not reproduce the uninterrupted training")
            for criterion, result in best.items():
                for name, tensor in result["model"].items():
                    torch.testing.assert_close(tensor, expected_best[criterion]["model"][name], rtol=0, atol=0)
            print(variant, "3 updates, exact resume, validated checkpoints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--allowed-sid", action="append", default=[])
    parser.add_argument("--minimum-free-bytes", type=int)
    parser.add_argument("--manifest")
    parser.add_argument("--manifest-sha")
    args = parser.parse_args()
    if args.smoke:
        if args.root:
            parser.error("Synthetic smoke does not use a protected storage path")
        smoke()
        return
    if not all((args.root, args.minimum_free_bytes, args.manifest, args.manifest_sha)):
        parser.error("Protected execution requires storage and bound development manifest")
    root = protected_root(args.root, authorized=args.authorized, allowed_sids=args.allowed_sid,
                          minimum_free_bytes=args.minimum_free_bytes)
    (train, validation), budget = bind_development(root, args.manifest, args.manifest_sha)
    run = root / ("trace-r10-" + args.manifest_sha[:16])
    if run.resolve() != run:
        raise PermissionError("Run directory is redirected")
    run.mkdir(exist_ok=True)
    for seed in SEEDS:
        for variant in VARIANTS:
            destination = run/f"{variant}-{seed}"
            if destination.resolve() != destination:
                raise PermissionError("Checkpoint directory is redirected")
            destination.mkdir(exist_ok=True)
            fit(train, validation, destination, variant=variant, seed=seed,
                identity=args.manifest_sha, **budget)


if __name__ == "__main__":
    main()
