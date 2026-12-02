"""Isolated, resumable R8B stochastic scoring on common-48 panels."""
import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import yaml

from audit_release import ROOT
from benchmark_provenance import governed_manifest
from simulation_support import peak_rss_mib
from stochastic_rollout import STREAMS, load_models, persistence, trajectories
from r3_long import HOURS, SEEDS
from benchmark_execution import HERE, MODELS, load_one, sha
from benchmark_replay import bound_paths

PANEL = 64
CHUNK = 16
DRAWS = 200
METRICS = ("crps", "energy")
PARTITIONS = ("internal", "external")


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


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def atomic_json(path, payload):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def context(root):
    governed_manifest(root, True)
    run, locations, stats = bound_paths(root)
    manifest = HERE / "R8B_execution_manifest.yaml"
    contract = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if (contract["paths"] != DRAWS or contract["streams"] != list(STREAMS)
            or contract["horizons"] != list(HOURS) or contract["panel_cap_per_system"] != PANEL):
        raise ValueError("Runner differs from frozen R8B protocol")
    with (HERE / "R3_metric_stability_matrix.csv").open(newline="") as stream:
        qualified = {(r["model"], int(r["horizon"]), r["metric"]) for r in csv.DictReader(stream)
                     if r["decision"] == "GO" and r["budget"] == "200" and r["seeds_passed"] == "5"}
    if not {(m, h, q) for m in MODELS for h in HOURS for q in METRICS} <= qualified:
        raise ValueError("Missing R3 convergence decision")
    hashes = {p.name: sha(p) for p in (manifest, Path(__file__), HERE / "r1ter_downstream.py",
              HERE / "R3_metric_stability_matrix.csv", run / "execution.json", run / "preflight.json")}
    identity = dict(hashes=hashes, torch=torch.__version__, numpy=np.__version__, threads=4)
    return run, locations, stats, identity


def sentinel(root, locations, stats, destination, identity):
    clock = time.perf_counter()
    candidates = []
    for path in locations["development"]:
        if getattr(path.stat(), "st_file_attributes", 0) & 0x401000:
            continue
        try:
            x, y, m, _ = load_one(path, stats)
        except OSError:
            continue
        if len(x) >= 52:
            candidates.append((x[:4], y[4:52], m[4:52]))
        if len(candidates) == 8:
            break
    if len(candidates) != 8:
        raise ValueError("Insufficient readable development sentinel patients")
    x, y, m = (torch.from_numpy(np.stack(a)) for a in zip(*candidates))
    p = persistence(x, 48)
    a = score(p[None], y, m)
    b = score(p[None].expand(DRAWS, -1, -1, -1), y, m)
    # The matrix-product distance kernel has roundoff for duplicate vectors.
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-12)
    times = {}
    for name, model in load_models(root, 17):
        start = time.perf_counter()
        for seed in STREAMS:
            gen = torch.Generator().manual_seed(seed)
            paths = trajectories(name, model, x, 48, draws=DRAWS, generator=gen)
            if paths.shape != (DRAWS, 8, 48, 33) or not torch.isfinite(paths).all():
                raise ValueError("Invalid sentinel trajectories")
            if seed == STREAMS[0]:
                first = paths[0].clone()
                replay = trajectories(name, model, x, 48, draws=DRAWS,
                                      generator=torch.Generator().manual_seed(seed))
                if not torch.equal(paths, replay):
                    raise ValueError("Non-reproducible independent stream")
            elif torch.equal(first, paths[0]):
                raise ValueError("Independent streams produced identical paths")
            score(paths, y, m)
        times[name] = time.perf_counter() - start
        print("development sentinel", name, times[name], flush=True)
    artifact = destination / "development_resume_fixture.npz"
    atomic_npz(artifact, scores=a)
    with np.load(artifact, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["scores"], a)
    projection = sum(times.values()) * len(SEEDS) * (2 * PANEL) / 8
    free = shutil.disk_usage(destination).free
    if free < 1024**3 or projection > 3600:
        raise RuntimeError(f"Frozen budget fails: {projection:.0f}s projected, {free} bytes free")
    receipt = dict(identity=identity, patients=8, seconds=time.perf_counter()-clock,
                   timing_seconds_by_model=times, projected_panel_seconds=projection,
                   peak_rss_mib=peak_rss_mib(), free_bytes=free, cpu_count=os.cpu_count(),
                   cuda_available=torch.cuda.is_available(), resume_fixture_sha256=sha(artifact))
    atomic_json(destination / "preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def prepare(run, locations, stats, destination, part):
    path = destination / f"{part}_panel.npz"
    receipt = destination / f"{part}_panel.json"
    if receipt.exists():
        if sha(path) != json.loads(receipt.read_text())["panel_sha256"]:
            raise ValueError("Staged panel digest mismatch")
        return path
    with np.load(run / part / "persistence.npz", allow_pickle=False) as original:
        flow = original["flows"][1, 4]
    patients = np.flatnonzero(flow)
    rng = np.random.default_rng(4317)
    origins = {int(i): int(rng.integers(3, 3 + flow[i])) for i in patients}
    selected = set(rng.choice(patients, min(PANEL, len(patients)), replace=False))
    truth, mask = hashlib.sha256(), hashlib.sha256()
    panel = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, (x, y, m, _) in enumerate(pool.map(lambda f: load_one(f, stats), locations[part])):
            if max(0, len(y) - 51) != flow[i]:
                raise ValueError("Frozen common-48 eligibility mismatch")
            if part == "internal":
                index = np.arange(3, len(y)-4)[:, None] + np.arange(1, 49)
                active = index < len(y)
                take = np.minimum(index, len(y)-1)
                truth.update(np.ascontiguousarray(np.where(active[..., None], y[take], 0)))
                mask.update(np.ascontiguousarray(active[..., None] & m[take]))
            else:
                truth.update(np.ascontiguousarray(y))
                mask.update(np.ascontiguousarray(m))
            if i in selected:
                t = origins[i]
                panel.append((i, t, x[t-3:t+1], y[t+1:t+49], m[t+1:t+49]))
    keys = ("truth_sha256", "mask_sha256") if part == "internal" else (
            "processed_truth_stream_sha256", "processed_mask_stream_sha256")
    signature = json.loads((ROOT / "statistics" / part / f"{part}_ground_truth_signature.json").read_text())
    if (truth.hexdigest(), mask.hexdigest()) != tuple(signature[k] for k in keys):
        raise ValueError("Frozen truth and mask digests differ")
    ids, t, x, y, m = (np.stack(a) for a in zip(*panel))
    atomic_npz(path, ids=ids, t=t, x=x, y=y, m=m)
    atomic_json(receipt, dict(eligible=len(patients), selected=len(panel), panel_sha256=sha(path),
                             truth_sha256=truth.hexdigest(), mask_sha256=mask.hexdigest()))
    print(part, "panel staged with reverified historical truth/mask digests", flush=True)
    return path


def evaluate(root, run, locations, stats, destination, identity):
    receipt = json.loads((destination / "preflight.json").read_text())
    if receipt["identity"] != identity:
        raise ValueError("Preflight identity differs")
    panels = {part: prepare(run, locations, stats, destination, part) for part in PARTITIONS}
    for seed in SEEDS:
        for name, model in load_models(root, seed):
            for part, panel in panels.items():
                with np.load(panel, allow_pickle=False) as a:
                    x, y, m = (torch.from_numpy(a[k]) for k in ("x", "y", "m"))
                clock = time.perf_counter()
                for at in range(0, len(x), CHUNK):
                    sl = slice(at, at + CHUNK)
                    for stream in STREAMS:
                        path = destination / f"{part}_{name}_{seed}_{stream}_{at}.npz"
                        if path.exists():
                            with np.load(path, allow_pickle=False) as old:
                                if (old["scores"].shape != (len(x[sl]), len(HOURS), 3)
                                        or not np.isfinite(old["scores"]).all()
                                        or str(old["panel"]) != sha(panel)):
                                    raise ValueError(f"Invalid saved shard: {path.name}")
                            continue
                        substream = int(np.random.SeedSequence([stream, at]).generate_state(1)[0])
                        paths = trajectories(name, model, x[sl], 48, draws=DRAWS,
                                             generator=torch.Generator().manual_seed(substream))
                        if not torch.isfinite(paths).all():
                            raise FloatingPointError("Nonfinite frozen paths")
                        atomic_npz(path, scores=score(paths, y[sl], m[sl]), panel=sha(panel))
                print(part, name, seed, round(time.perf_counter()-clock, 2), flush=True)
    atomic_json(destination / "complete.json", dict(identity=identity, peak_rss_mib=peak_rss_mib()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("mode", choices=("preflight", "evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.private_root.resolve()
    output = root / "outputs/trace_r8b_locked_v1"
    if output.resolve().parent != (root / "outputs").resolve() or output.is_symlink():
        raise ValueError("R8B output must be isolated in authorized research storage")
    run, locations, stats, identity = context(root)
    if args.mode == "preflight":
        output.mkdir(exist_ok=True)
        if (output / "preflight.json").exists():
            raise FileExistsError("Completed preflight receipt already exists")
        sentinel(root, locations, stats, output, identity)
    else:
        evaluate(root, run, locations, stats, output, identity)
