"""Prepare the authorized Set A development run and bind an equal update budget."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from clinical_manifest import sha
from develop_baselines import training_records
from objective_alignment import DirectGRU, eligible_origins, historical_gru, objective
from protected_storage import protected_root
from benchmark_execution import load_one
from train_aligned import VARIANTS, bind_development, validation_scores
from validate_frozen_rssm import verified_data_root


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def windows(records, *, panel):
    rng = np.random.default_rng(4317)
    selected = []
    for patient, (x, y, mask, _) in enumerate(records):
        origins = eligible_origins(len(y), 48)
        if not origins:
            continue
        take = [rng.choice(origins)] if panel else origins
        for t in take:
            selected.append((x[t-3:t+1], y[t+1:t+49], mask[t+1:t+49], patient, t))
    if panel:
        indices = sorted(rng.choice(len(selected), min(128, len(selected)), replace=False))
        selected = [selected[i] for i in indices]
    return tuple(np.stack(column) for column in zip(*selected))


def reference(path):
    return {"filename": path.name, "sha256": sha(path)}


def stage(source, root):
    torch.set_num_threads(4)
    data, stats = verified_data_root(source)
    split = data / "splits/setA_patient_split.csv"
    scale = data / "audit/frozen_training_stats.json"
    provenance = data / "audit/training_audit_provenance.json"
    folder = source / "data_external/physionet2019/training_setA"
    with split.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["file_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate patient in frozen split")
    names = {k: sorted(r["file_id"] for r in rows if r["split"] == k) for k in ("train", "validation")}
    if tuple(map(len, names.values())) != (14198, 3011):
        raise ValueError("Unexpected frozen split sizes")
    for group in names.values():
        if any(Path(n).name != n or not n.endswith(".psv") for n in group):
            raise ValueError("Invalid input record reference")
    receipts = {}
    for key, path in (("partition", split), ("preprocessing", scale), ("source_snapshot", provenance),
                      ("selection_protocol", HERE / "R10_FROZEN_PROTOCOL.md")):
        dest = root/("r10-"+key+path.suffix)
        with dest.open("xb") as output, path.open("rb") as stream:
            shutil.copyfileobj(stream, output)
        receipts[key] = reference(dest)
    approval = root / "trace-active-research-authorization.json"
    write_json(approval, {
        "authority": "User-supplied institutional authorization in the TRACE conversation",
        "scope": "Real-data experiments and protected output in the approved workspace during active research",
        "final_retention": "pending; no automatic deletion and no external archiving",
    })
    receipts["retention_approval"] = reference(approval)

    fit = windows(training_records(data, stats, folder, names["train"]), panel=False)
    print("Prepared frozen Set A train origins", len(fit[0]), flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool:
        val = windows(pool.map(lambda name: load_one(folder/name, stats), names["validation"]), panel=True)
    print("Prepared frozen Set A validation panel", len(val[0]), flush=True)
    # Use distinct numeric namespaces for the disjoint, verified source splits.
    val = (*val[:3], val[3]+len(names["train"]), val[4])
    inputs = {}
    for key, designation, arrays in (("train","train",fit), ("checkpoint_validation","validation",val)):
        path = root / ("r10-"+key+".npz")
        x,y,m,p,t = arrays
        digest = hashlib.sha256()
        for column in (p,t):
            digest.update(np.ascontiguousarray(column).tobytes())
        with path.open("xb") as stream:
            np.savez(stream,x=x,y=y,mask=m,patient=p,origin=t)
        inputs[key] = dict(**reference(path), system="A", split=designation,
                           ordered_keys_sha256=digest.hexdigest())

    batch = 128
    timings = {}
    x,y,m = map(torch.from_numpy, fit[:3])
    validation = tuple(map(torch.from_numpy,val[:3]))
    for variant in VARIANTS:
        torch.manual_seed(17)
        model = DirectGRU() if variant == "direct48" else historical_gru()
        optim = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        elapsed = []
        for i in range(8):
            ids = np.random.default_rng(4317+i).integers(len(x),size=batch)
            begin = time.perf_counter()
            optim.zero_grad(set_to_none=True)
            loss = objective(model,variant,x[ids],y[ids],m[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            elapsed.append(time.perf_counter()-begin)
        begin = time.perf_counter()
        validation_scores(model,variant,validation,batch,10)
        timings[variant] = {"median_update_seconds":float(np.median(elapsed[2:])),
                            "validation_seconds":time.perf_counter()-begin}
    # Use the slowest observed variant to set one matched cap, limited to 1500 updates.
    slow=max(row["median_update_seconds"] for row in timings.values())
    updates=min(1500,max(100,int(90/slow)))
    budget={"updates":updates,"batch_size":batch,"cadence":max(1,updates//5),"minimum_support":10}
    report=root/"r10-pilot-timing.json"
    write_json(report,{"timings":timings,"selection_panel":"128 or fewer Set A validation patients",
                       "budget":budget,"threads":4})
    code=("r10_training_stage.py","objective_alignment.py","clinical_manifest.py")
    manifest = root/"r10-development.json"
    write_json(manifest,{"schema_version":1,"stage":"r10_development","receipts":receipts,
                         "code_sha256":{n:sha(HERE/n) for n in code},"budget":budget,"inputs":inputs})
    bind_development(root,manifest.name,sha(manifest))
    inventory=root/"trace-artifact-inventory.json"
    descriptions={path.name:"R10 input provenance or active research run input" for path in root.iterdir()
                  if path.is_file() and path.name.startswith(("r10-","trace-"))}
    write_json(inventory,[{"location":n,"purpose":p,"created_utc":time.strftime(
        "%Y-%m-%dT%H:%M:%SZ",time.gmtime((root/n).stat().st_ctime)),
        "retention_status":"active research; final disposition pending"} for n,p in sorted(descriptions.items())])
    print("Validated R10 manifest SHA",sha(manifest), "Budget",budget,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--authorized",action="store_true")
    parser.add_argument("--allowed-sid",action="append",default=[])
    args=parser.parse_args()
    protected=protected_root(args.root,authorized=args.authorized,allowed_sids=args.allowed_sid,
                             minimum_free_bytes=15*1024**3)
    stage(args.source.resolve(),protected)
