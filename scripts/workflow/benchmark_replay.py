"""Recovery: fresh frozen common-48 inference where the Set B archive cannot hydrate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from benchmark_execution import HORIZONS, MODELS, SEEDS, load_one, names, snapshot_paths, verified_data_root
from stochastic_rollout import load_models, trajectories


def bound_paths(root):
    data,stats=verified_data_root(root)
    locations=names(root,data)
    run=root/"outputs/trace_r8a_locked_recovery"
    state=json.loads((run/"execution.json").read_text())
    receipt=json.loads((run/"preflight.json").read_text())
    from trace.physionet2019.pipeline import sha
    if (receipt["execution_sha256"]!=sha(run/"execution.json")
            or snapshot_paths(root,locations)!=state["source_snapshot_receipts"]):
        raise ValueError("Recovery provenance no longer matches")
    return run,locations,stats


def prepare(root):
    run,locations,stats=bound_paths(root)
    destination=run/"external_fixed_replay"
    destination.mkdir(exist_ok=True)
    if (destination/"inputs.json").is_file():
        return
    # Persistence has already cryptographically matched the frozen B target/mask streams.
    with np.load(run/"external/persistence.npz",allow_pickle=False) as f:
        flow=f["flows"][1,4]
    expected=int(flow.sum())
    mm={k:np.lib.format.open_memmap(destination/f"{k}.npy",mode="w+",dtype=dtype,shape=shape)
        for k,dtype,shape in (("x",np.float32,(expected,4,99)),("y",np.float32,(expected,48,33)),
                              ("m",bool,(expected,48,33)),("owner",np.int32,(expected,)))}
    paths=locations["external"]
    cursor=0
    ids=np.flatnonzero(flow)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i,(x,y,m,_) in zip(ids,pool.map(lambda j:load_one(paths[j],stats),ids)):
            t=np.arange(3,len(y)-48)
            if len(t)!=flow[i]:
                raise ValueError("Common-48 owner support differs")
            part=slice(cursor,cursor+len(t))
            mm["x"][part]=x[t[:,None]+np.arange(-3,1)]
            target=t[:,None]+np.arange(1,49)
            mm["y"][part],mm["m"][part],mm["owner"][part]=y[target],m[target],i
            cursor+=len(t)
    for a in mm.values():
        a.flush()
    if cursor!=expected:
        raise ValueError("Incomplete fixed support staging")
    with (destination/"inputs.json").open("x",encoding="utf-8") as f:
        json.dump(dict(origins=expected,patients=len(flow),scope="original common-48 origins only"),f)
    print("Fresh Set B fixed inputs prepared:",expected,flush=True)


def add_stats(result,p,y,m,owner):
    p=np.asarray(p,dtype=np.float64)
    pair=m[:,1:] & m[:,:-1]
    dy=np.diff(y,axis=1).astype(np.float64)
    dp=np.diff(p,axis=1).astype(np.float64)
    running=[np.cumsum(np.where(pair,v,0),axis=1,dtype=np.float64)
             for v in (pair,np.abs(dp-dy),dy,dy*dy,dp,dp*dp)]
    for k,h in enumerate(HORIZONS):
        active=m[:,h-1]
        values=[active,np.where(active,np.abs(p[:,h-1]-y[:,h-1]),0)]
        if h>1:
            values.extend(a[:,h-2] for a in running)
        for field,v in enumerate(values):
            np.add.at(result[k,:,:,field],owner,v)


@torch.no_grad()
def evaluate(root,model_name):
    run,_,_=bound_paths(root)
    folder=run/"external_fixed_replay"
    contract=json.loads((folder/"inputs.json").read_text())
    x,y,m,i=[np.load(folder/f"{k}.npy",mmap_mode="r") for k in ("x","y","m","owner")]
    for seed in SEEDS:
        out=folder/f"{model_name}_{seed}.npy"
        if out.is_file():
            continue
        if model_name=="linear_ar" and seed!=SEEDS[0]:
            # The verified frozen grid contains byte-identical copies of this AR.
            digests=[row["checkpoint_hash"] for row in json.loads(
                (root/"outputs/v4_internal/frozen_seed_checkpoint_manifest.json").read_text())
                     if row["model"]=="linear_ar"]
            if len(set(digests))!=1:
                raise ValueError("AR fit is not byte-identical across seed labels")
            tmp=out.with_suffix(".partial")
            shutil.copyfile(folder/f"linear_ar_{SEEDS[0]}.npy",tmp)
            os.replace(tmp,out)
            continue
        model=dict(load_models(root,seed))[model_name]
        result=np.zeros((5,contract["patients"],33,8),dtype=np.float64)
        start=time.perf_counter()
        for at in range(0,len(x),512):
            sl=slice(at,at+512)
            context=torch.from_numpy(np.asarray(x[sl]).copy())
            pred=trajectories(model_name,model,context,48).numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError("Nonfinite frozen forecast")
            add_stats(result,pred,y[sl],m[sl],i[sl])
        tmp=out.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.save(f,result,allow_pickle=False)
        os.replace(tmp,out)
        print(model_name,seed,"fresh Set B common-48 finished",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("command",choices=("prepare",*MODELS))
    args=parser.parse_args()
    torch.set_num_threads(4)
    root=args.private_root.resolve()
    (prepare(root) if args.command=="prepare" else evaluate(root,args.command))
