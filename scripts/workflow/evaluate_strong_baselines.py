"""Run R11 on hash-bound hourly histories under the protected storage gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from clinical_manifest import bound_file, load_manifest, sha
from clinical_statistics import HORIZONS, aggregate, matching_support, paired_macro, patient_statistics
from protected_storage import protected_root
from strong_point_baselines import reference_forecast, select_damping


def archive(root, item, system, split):
    if (item["system"], item["split"]) != (system, split):
        raise ValueError("Unexpected baseline partition")
    path = bound_file(root, item["filename"], item["sha256"])
    with np.load(path, allow_pickle=False) as arrays:
        values, mask, offsets, owner, origins = [
            arrays[name] for name in ("values", "mask", "offsets", "patient_index", "origin")
        ]
    if (values.ndim != 2 or values.shape[1] != 33 or mask.shape != values.shape
            or mask.dtype != np.bool_ or offsets.ndim != 1 or offsets.dtype.kind not in "iu"
            or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(values)
            or np.any(offsets[1:] <= offsets[:-1]) or owner.shape != origins.shape
            or owner.ndim != 1 or not len(owner) or owner.dtype.kind not in "iu"
            or origins.dtype.kind not in "iu" or np.any(owner < 0) or np.any(owner >= len(offsets)-1)
            or np.any(origins < 3) or np.any(origins+48 >= offsets[owner+1]-offsets[owner])
            or not np.isfinite(values[mask]).all()):
        raise ValueError("Invalid patient offsets, masks or origin eligibility")
    keys = np.stack((owner, origins), axis=1)
    if (len(np.unique(keys, axis=0)) != len(keys)
            or hashlib.sha256(keys.tobytes()).hexdigest() != item["ordered_keys_sha256"]):
        raise ValueError("Duplicate or mismatched baseline origin keys")
    return values, mask, offsets, owner, origins


def origins_for(data):
    values, mask, offsets, owner, origins = data
    for p, t in zip(owner, origins):
        start = int(offsets[p])
        at = start + int(t)
        yield values[start:at+1], mask[start:at+1], values[at+1:at+49], mask[at+1:at+49]


def qualify(data):
    return select_damping(((x, m, y[-1], use[-1]) for x,m,y,use in origins_for(data)),
                          source="A", split="validation")


def evaluate(data, rate, draws):
    _, _, offsets, patient, _ = data
    variants = ("persistence", "rolling4", "damped")
    stats = {v: np.zeros((len(offsets)-1, len(HORIZONS), 33, 4)) for v in variants}
    leads = np.arange(1, 49)
    for i, (x, m, y, use) in enumerate(origins_for(data)):
        for v in variants:
            pred = reference_forecast(x, m, leads, variant=v, damping=rate)
            stats[v][patient[i]] += patient_statistics(pred[None], y[None], use[None], [0], 1)[0]
    rows = []
    for v in variants:
        matching_support(stats[v][None], stats["persistence"])
        for j,h in enumerate(HORIZONS):
            for metric, columns in (("State MacroMAE", slice(0,2)),("DynamicMAE",slice(2,4))):
                candidate = stats[v][:,j,:,columns]
                reference = stats["persistence"][:,j,:,columns]
                summary = aggregate(candidate)
                effects = paired_macro(candidate[None], reference, draws=draws, resample_seeds=False)
                finite = effects[np.isfinite(effects)]
                interval = np.quantile(finite,[.025,.975]).tolist() if len(finite) else None
                rows.append(dict(model=v, horizon=h, metric=metric,
                                 difference=summary["variable_macro"]-aggregate(reference)["variable_macro"],
                                 interval=interval, finite_draws=len(finite),
                                 **{k: val.tolist() if isinstance(val,np.ndarray) else val
                                    for k,val in summary.items()}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--allowed-sid", action="append", default=[])
    parser.add_argument("--minimum-free-bytes", type=int, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha", required=True)
    args = parser.parse_args()
    root = protected_root(args.root, authorized=args.authorized, allowed_sids=args.allowed_sid,
                          minimum_free_bytes=args.minimum_free_bytes)
    manifest = load_manifest(root, args.manifest, args.manifest_sha, stage="r11_baselines")
    for name in ("r11_clinical_stage.py", "strong_point_baselines.py", "clinical_statistics.py", "clinical_manifest.py"):
        if sha(Path(__file__).with_name(name)) != manifest["code_sha256"].get(name):
            raise ValueError("Baseline implementation digest mismatch")
    inputs = manifest["inputs"]
    if set(inputs) != {"validation", "set_a_evaluation", "set_b"} or manifest["budget"] != {"draws": 2000}:
        raise ValueError("Unexpected evaluation inputs or pointwise budget")
    selection = root / ("r11-selection-" + args.manifest_sha[:16] + ".json")
    if selection.exists():
        if selection.resolve(strict=True) != selection:
            raise PermissionError("Baseline selection record is redirected")
        previous = json.loads(selection.read_text(encoding="utf-8"))
        if previous != {"manifest_sha256": args.manifest_sha, "rate": previous.get("rate")}:
            raise ValueError("Invalid frozen selection record")
        rate = previous["rate"]
        from strong_point_baselines import DAMPING_GRID
        if rate not in DAMPING_GRID:
            raise ValueError("Frozen damping outside the declared grid")
    else:
        rate = qualify(archive(root, inputs["validation"], "A", "validation"))
        with selection.open("x", encoding="utf-8") as stream:
            json.dump({"manifest_sha256": args.manifest_sha, "rate": rate}, stream)
    out = {}
    for key, system, split in (("set_a_evaluation", "A", "internal_test"), ("set_b", "B", "external")):
        out[key] = evaluate(archive(root, inputs[key], system, split), rate, 2000)
    with (root / ("r11-results-" + args.manifest_sha[:16] + ".json")).open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
