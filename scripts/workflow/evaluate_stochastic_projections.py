"""Protected trajectory illustrations and joint projection checks on the R13 panel."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluate_gaussian_references import HORIZONS, bound_paths, load_one, protected_root, sample, sha
from stochastic_rollout import load_models, trajectories


def run(source, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.set_num_threads(4)
    reference = root / "r13-reference-contract.json"
    frozen = json.loads(reference.read_text())
    archive, locations, stats = bound_paths(source)
    marginal = Path(__file__).resolve().parents[1] / "gaussian_persistence_parameters.csv"
    factors = marginal.with_name("gaussian_joint_factors.json")
    if (sha(marginal), sha(factors), sha(archive / "execution.json")) != (
        frozen["params_sha256"], frozen["factors_sha256"], frozen["archive_sha256"]
    ):
        raise ValueError("Frozen reference inputs differ")
    with marginal.open(newline="") as stream:
        sd = np.array([float(r["moment_sd"]) for r in csv.DictReader(stream)]).reshape(48, 33)
    frozen_factors = json.loads(factors.read_text())
    pair = tuple(np.array(frozen_factors[k]) for k in ("temporal_cholesky", "variable_cholesky"))
    state = dict(reference_sha256=sha(reference), code_sha256=sha(Path(__file__)),
                 seed=17, stream=frozen["streams"][0], nominal=.9,
                 projections=["observed standardized cell mean", "alternating lead signs"],
                 illustration="first three sorted panel members with at least eight observed HR values")
    receipt = root / "r13-projection-contract.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != state:
            raise ValueError("Diagnostic contract changed")
    else:
        with receipt.open("x", encoding="utf-8") as file:
            json.dump(state, file, indent=2)
    model = next(m for name, m in load_models(source, state["seed"]) if name == "gru")
    for part in ("internal", "external"):
        aggregate_path = root / f"r13-projection-{part}-aggregate.json"
        if aggregate_path.exists():
            continue
        with np.load(archive / part / "persistence.npz", allow_pickle=False) as data:
            flow = data["flows"][1, HORIZONS.index(48)]
        rng = np.random.default_rng(frozen["selection_seed"])
        valid = np.flatnonzero(flow)
        origins = {int(i): int(rng.integers(3, 3 + flow[i])) for i in valid}
        panel = sorted(rng.choice(valid, frozen["size_per_system"], replace=False))
        ctx, y, mask = [], [], []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, (x, target, observed, _) in zip(panel, pool.map(lambda i: load_one(locations[part][i], stats), panel)):
                if len(target) - 51 != flow[i]:
                    raise ValueError("Frozen R13 origin support differs")
                t = origins[i]
                ctx.append(x[t-3:t+1])
                y.append(target[t+1:t+49])
                mask.append(observed[t+1:t+49])
        ctx, y, mask = map(np.stack, (ctx, y, mask))
        illustrations = np.flatnonzero(mask[:, :, 0].sum(1) >= 8)[:3]
        fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True, squeeze=False)
        leads = np.arange(1, 49)
        weights = np.stack((np.ones(48), (-1.) ** leads))
        outcomes = np.einsum("ntv,kt->nk", np.where(mask, y, 0), weights)
        eligible = mask.any((1, 2))
        covered = {label: [] for label in ("marginal", "correlated", "gru")}
        for start in range(0, len(ctx), 16):
            sl = slice(start, start + 16)
            stream = state["stream"]
            seed = int(np.random.SeedSequence([stream, start]).generate_state(1)[0])
            p = torch.from_numpy(ctx[sl])
            center = np.broadcast_to(np.where(ctx[sl, -1, 66:] >= 0, ctx[sl, -1, :33], 0)[:, None], y[sl].shape)
            for label, covariance in (("marginal", None), ("correlated", pair), ("gru", None)):
                if label == "gru":
                    paths = trajectories("gru", model, p, 48, draws=frozen["paths"],
                                         generator=torch.Generator().manual_seed(seed)).numpy()
                else:
                    generator = np.random.default_rng(np.random.SeedSequence([stream, start]))
                    paths = sample(center, sd, generator, frozen["paths"], covariance)
                vals = np.einsum("sntv,kt->snk", np.where(mask[sl][None], paths, 0), weights)
                lo, hi = np.quantile(vals, [.05, .95], axis=0)
                covered[label].append(((outcomes[sl] >= lo) & (outcomes[sl] <= hi))[eligible[sl]])
                if label == "marginal":
                    continue
                for j, member in enumerate(illustrations):
                    if start <= member < start + len(p):
                        bands = np.quantile(paths[:, member-start, :, 0], [.05, .5, .95], axis=0)
                        ax = axes[j, 0]
                        ax.fill_between(leads, bands[0], bands[2], alpha=.12)
                        ax.plot(leads, bands[1], label=label)
        for j, member in enumerate(illustrations):
            ax = axes[j, 0]
            use = mask[member, :, 0]
            ax.scatter(leads[use], y[member, use, 0], s=10, c="black", label="observed")
            ax.set_ylabel("Standardized HR")
        axes[0, 0].legend()
        axes[-1, 0].set_xlabel("Forecast lead (hours)")
        figure_path = root / f"r13-trajectory-illustrations-{part}.png"
        if not figure_path.exists():
            with figure_path.open("xb") as file:
                fig.savefig(file, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        result = {label: np.concatenate(rows).mean(0).tolist() for label, rows in covered.items()}
        with aggregate_path.open("x", encoding="utf-8") as file:
            json.dump(dict(contract_sha256=sha(receipt), patients=int(eligible.sum()),
                           nominal=state["nominal"], coverage=result), file, allow_nan=False)
        print("R13 joint projections", part, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--allowed-sid", action="append", default=[])
    args = parser.parse_args()
    root = protected_root(args.root, authorized=args.authorized, allowed_sids=args.allowed_sid,
                          minimum_free_bytes=15 * 1024**3)
    run(args.source.resolve(), root)
