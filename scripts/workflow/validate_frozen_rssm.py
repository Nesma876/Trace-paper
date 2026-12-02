"""Read-only Set A validation replay of the five historical RSSM checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from trace.physionet2019 import internal
from trace.physionet2019.internal_training import validate
from trace.physionet2019.pipeline import sha
from trace.physionet2019.policy import load_frozen_preprocessing

from rssm_predictive import marginal_nll_sum, prior_components


def verified_data_root(root):
    data_out = root / "outputs/v4_physionet2019"
    manifest = json.loads((data_out / "audit/final_freeze_manifest.json").read_text())
    stats = load_frozen_preprocessing(data_out)
    for name, expected in manifest["frozen_artifacts"].items():
        if sha(internal.CONFIG_PATH.parent / name) != expected:
            raise ValueError(f"Frozen config hash mismatch for {name}")
    if (stats["fit_source"], stats["fit_split"]) != ("A", "train") or not manifest["external_test_locked"]:
        raise ValueError("Expected Set A train statistics and an external lock")
    return data_out, stats


def development_windows(root, data_out, stats, split):
    if split not in {"train", "validation"}:
        raise ValueError("Revision diagnostics only accept the Set A development splits")
    parsed = 0
    read_psv = internal.read_psv

    def read_with_progress(path):
        nonlocal parsed
        result = read_psv(path)
        parsed += 1
        if parsed % 500 == 0:
            print(f"Set A {split}: {parsed} records parsed", flush=True)
        return result

    with patch.multiple(internal, REPO=root, DATA_OUT=data_out, read_psv=read_with_progress), patch.object(internal, "verify", return_value=stats):
        data = internal.windows(internal.load_patients(split))
    print(f"Set A {split}: {parsed} records, {len(data[0])} windows", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--window-subsample", type=int, help="deterministic uniform validation-window diagnostic")
    parser.add_argument("--prefix-draws", type=int, nargs="*", default=[])
    parser.add_argument("--mc-seed", type=int, default=4317)
    args = parser.parse_args()
    budgets = sorted(set([*args.prefix_draws, args.draws]))
    if budgets[0] < 1 or budgets[-1] > args.draws:
        raise ValueError("Prefix draw counts must be between 1 and the maximum draw count")
    root = args.private_root.resolve(strict=True)
    if args.output.resolve().is_relative_to(root) and not args.output.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Place the output in the revision directory or outside the original run")
    torch.set_num_threads(4)
    data_out, stats = verified_data_root(root)
    records = json.loads((root / "outputs/v4_internal/frozen_seed_checkpoint_manifest.json").read_text())
    data = development_windows(root, data_out, stats, "validation")
    if args.window_subsample is not None:
        if not 1 <= args.window_subsample <= len(data[0]):
            raise ValueError("Validation-window subsample is outside available support")
        order = torch.randperm(len(data[0]), generator=torch.Generator().manual_seed(4317))
        chosen = order[:args.window_subsample].sort().values
        data = tuple(a[chosen] for a in data)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        for seed in internal.config()["seeds"]:
            record, = [r for r in records if r["model"] == "rssm" and r["seed"] == seed]
            checkpoint = root / "checkpoints/v4_internal/rssm" / str(seed) / "model.pt"
            if sha(checkpoint) != record["checkpoint_hash"] or sha(internal.CONFIG_PATH) != record["config_hash"]:
                raise ValueError(f"Checkpoint or config hash mismatch for seed {seed}")
            model = internal.make_model("rssm").to(args.device)
            model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
            model.eval()
            start = time.perf_counter()
            legacy = validate(model, tuple(a.to(args.device) for a in data))
            generator = torch.Generator(device=args.device).manual_seed(args.mc_seed)
            x, y, mask = data
            totals = dict.fromkeys(budgets, 0.)
            count = 0
            for start_row in range(0, len(x), 128):
                batch = slice(start_row, start_row + 128)
                mean, lv = prior_components(model, x[batch].to(args.device), args.draws, generator=generator)
                target = y[batch, -1].to(args.device)
                observed = mask[batch, -1].to(args.device)
                for budget in budgets:
                    value, n = marginal_nll_sum(mean[:budget], lv[:budget], target, observed)
                    totals[budget] += float(value)
                count += n
            if count != legacy["observed_targets"]:
                raise ValueError("Historical and mixture scoring masks differ")
            row = dict(seed=seed, epoch=record["best_epoch"], windows=len(x), observed_targets=count,
                       recorded_nll=record["validation_nll"], replay_nll=legacy["nll"],
                       replay_micro_mae=legacy["mae"], prior_mixture_nll=totals[args.draws] / count,
                       draws=args.draws, mc_seed=args.mc_seed, device=args.device, seconds=time.perf_counter() - start)
            row.update({f"prior_mixture_nll_at_{budget}": totals[budget] / count for budget in budgets[:-1]})
            if seed == internal.config()["seeds"][0]:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
