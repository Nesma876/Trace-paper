"""Isolated deterministic evaluation using verified frozen sufficient statistics."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import yaml

from audit_release import ROOT
from benchmark_provenance import governed_manifest
from simulation_support import write_rows
from stochastic_rollout import HORIZONS, load_models, trajectories
from persistence_statistics import sufficient
from cohort_diagnostics import characterize
from trace.physionet2019.data import read_psv
from trace.physionet2019.internal_evaluation import F
from trace.physionet2019.pipeline import sha
from trace.physionet2019.policy import model_values
from trace.physionet2019.preprocessing import transform_prefix
from trace.physionet2019.schema import HEADER
from validate_frozen_rssm import verified_data_root

HERE=Path(__file__).resolve().parent
SEEDS=(17,23,31,43,59)
MODELS=("linear_ar","gru","transformer","rssm")
FIELDS=("n","abs","dn","da","dtruth","dtruth2","dpred","dpred2")
SOURCES={"internal":"v4_internal","external":"v4_external"}
MIN_FREE=15*1024**3


def names(root,data):
    with (data/"splits/setA_patient_split.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    a={r["file_id"] for r in rows}
    directories={s: root/f"data_external/physionet2019/training_set{s}" for s in ("A","B")}
    b={p.name for p in directories["B"].glob("*.psv")}
    if len(a)!=len(rows) or a & b or len(b)!=20000:
        raise ValueError("Patient split uniqueness or cross-system separation failed")
    if a!={p.name for p in directories["A"].glob("*.psv")}:
        raise ValueError("Set A directory and split differ")
    dev=sorted(directories["A"]/r["file_id"] for r in rows if r["split"]=="validation")
    test=sorted(directories["A"]/r["file_id"] for r in rows if r["split"]=="internal_test")
    if (len(dev),len(test))!=(3011,3127):
        raise ValueError("Unexpected Set A split sizes")
    return dict(development=dev,internal=test,external=sorted(directories["B"]/n for n in b))


def load_one(path,stats):
    raw=read_psv(path)
    values=model_values(raw,stats)
    m=np.isfinite(values)
    y=np.where(m,(values-stats["means"])/stats["stds"],0).astype(np.float32)
    return transform_prefix(raw,stats),y,m,raw


def digest_for(root):
    """Preflight binds every file and decision needed to resume an identical run."""
    governed_manifest(root,True)
    data,stats=verified_data_root(root)
    location=names(root,data)
    artifacts={}
    for dataset,key in SOURCES.items():
        folder=root/"outputs"/key
        manifest_name="jbi_immutable_intermediate_manifest.json" if dataset=="internal" else "immutable_manifest.json"
        archived=json.loads((folder/"analysis"/manifest_name).read_text())
        lookup={Path(r["path"]).name:r["sha256"] for r in archived["artifacts"]}
        for name in MODELS:
            for seed in SEEDS:
                filename=f"{name}_{seed}_patient_stats.npz"
                if filename not in lookup:
                    raise ValueError(f"Archived receipt absent for {dataset}/{filename}")
                artifacts[f"{dataset}/{filename}"]=lookup[filename]
    digest={p.name:sha(p) for p in
            (HERE/"r8a_execution.py",HERE/"r8a_analysis.py",HERE/"R8A_protocol.md",HERE/"locked_evaluation_manifest.yaml")}
    return dict(protocol_sha256=digest,archive_sha256=artifacts,partition_sizes={k:len(v) for k,v in location.items()},
                split_sha256=stats["split_hash"],scale_sha256=sha(data/"audit/frozen_training_stats.json"),
                execution_scope="post-review deterministic only; new full persistence and verified learned archive replay plus fresh sentinels"),location,stats


def chunk(statistics,flow,i,x,y,m):
    for h_i,h in enumerate(HORIZONS):
        for s,need in enumerate((max(h,4),48)):
            t=np.arange(3,max(3,len(y)-need))
            flow[s,h_i,i]=len(t)
            statistics[s,h_i,i,:,:6]=sufficient(x,y,m,t,h).T


def archive_array(path,expected,reference):
    if sha(path)!=expected:
        raise ValueError(f"Archived statistic digest mismatch: {path.name}")
    with np.load(path,allow_pickle=False) as f:
        arr=f["statistics"]
        fields=f["fields"].tolist()
        take=[fields.index(k) for k in FIELDS]
        reduced=arr[...,take]
    if reduced.shape!=reference.shape or not np.array_equal(reduced[...,0],reference[...,0]) or not np.array_equal(reduced[...,2],reference[...,2]):
        raise ValueError("Archived endpoint or adjacent-pair masks differ from regenerated masks")
    return reduced


def load_cohort(paths,stats,folder):
    out=folder/"persistence.npz"
    if out.exists():
        return
    values=np.zeros((2,5,len(paths),33,8),dtype=np.float64)
    flows=np.zeros((2,5,len(paths)),dtype=np.int32)
    characterization={k:[] for k in ("Age","Gender","hours","SepsisLabel","HR_first_observed","MAP_first_observed",
                                      "observation_density","missingness","eligible_48_origins")}
    mask_stream=hashlib.sha256()
    truth_stream=hashlib.sha256()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for offset in range(0,len(paths),128):
            for idx,(x,y,m,raw) in enumerate(pool.map(lambda p:load_one(p,stats),paths[offset:offset+128]),offset):
                chunk(values,flows,idx,x,y,m)
                if folder.name=="internal":
                    # The original internal receipt hashes padded origin tensors,
                    # while the external receipt hashes the per-patient stream.
                    t=np.arange(3,len(y)-4)
                    indices=t[:,None]+np.arange(1,49)
                    valid=indices<len(y)
                    take=np.minimum(indices,len(y)-1)
                    truth_stream.update(np.ascontiguousarray(np.where(valid[...,None],y[take],0)))
                    mask_stream.update(np.ascontiguousarray(valid[...,None]&m[take]))
                else:
                    truth_stream.update(np.ascontiguousarray(y))
                    mask_stream.update(np.ascontiguousarray(m))
                for k in ("Age","Gender"):
                    characterization[k].append(raw[0,HEADER.index(k)])
                characterization["hours"].append(len(y))
                characterization["SepsisLabel"].append(raw[:,HEADER.index("SepsisLabel")].max())
                for var in ("HR","MAP"):
                    a=raw[:,HEADER.index(var)]
                    found=a[np.isfinite(a)]
                    characterization[f"{var}_first_observed"].append(found[0] if len(found) else np.nan)
                characterization["observation_density"].append(m.mean())
                characterization["missingness"].append(1-m.mean())
                characterization["eligible_48_origins"].append(flows[1,4,idx])
            if offset%2048==0:
                print(folder.name,"persistence patients",min(offset+128,len(paths)),flush=True)
    archived=ROOT/"statistics"/folder.name/"external_ground_truth_signature.json"
    if folder.name=="external":
        signature=json.loads(archived.read_text())
        if (mask_stream.hexdigest()!=signature["processed_mask_stream_sha256"] or
                truth_stream.hexdigest()!=signature["processed_truth_stream_sha256"]):
            raise ValueError("Set B processed truth or mask digest mismatch")
    elif folder.name=="internal":
        signature=json.loads((ROOT/"statistics/internal/internal_ground_truth_signature.json").read_text())
        if truth_stream.hexdigest()!=signature["truth_sha256"] or mask_stream.hexdigest()!=signature["mask_sha256"]:
            raise ValueError("Set A normalized target or mask digest mismatch")
    rows=characterize(characterization,flows[1,4]>0)
    tmp=folder/"persistence.partial.npz"
    np.savez_compressed(tmp,statistics=values,flows=flows,cohort_json=json.dumps(rows))
    os.replace(tmp,out)


def sentinel(root,paths,stats,folder):
    output=folder/"fresh_sentinel.csv"
    if output.exists():
        return
    indices=np.sort(np.random.default_rng(4317).choice(len(paths),size=min(32,len(paths)),replace=False))
    rows=[]
    for seed in SEEDS:
        for name,model in load_models(root,seed):
            numerator=denominator=0.
            worst=0.
            for i in indices:
                x,y,m,_=load_one(paths[i],stats)
                t=np.arange(3,len(y)-48)
                if not len(t):
                    continue
                context=torch.from_numpy(x[t[:,None]+np.arange(-3,1)])
                pred=trajectories(name,model,context,48)[:,-1].double().numpy()
                n=m[t+48].sum(0)
                err=(np.abs(pred-y[t+48])*m[t+48]).sum(0)
                archive_path=folder/f"{name}_{seed}.npy"
                if archive_path.is_file():
                    archived=np.load(archive_path,mmap_mode="r")[1,4,i]
                    worst=max(worst,float(np.abs(err-archived[:,1]).max()))
                    np.testing.assert_allclose(err,archived[:,1],atol=.003,rtol=2e-5)
                numerator+=err.sum()
                denominator+=n.sum()
            rows.append(dict(model=name,seed=seed,patients_sampled=len(indices),
                             observed_48=int(denominator),absolute_error_sum=numerator,
                             max_archived_patient_variable_absolute_difference=worst))
    tmp=folder/".sentinel"
    tmp.mkdir(exist_ok=True)
    write_rows(tmp,"fresh_sentinel.csv",rows)
    os.replace(tmp/"fresh_sentinel.csv",output)


def snapshot_paths(root,locations):
    snapshot=root/"outputs/trace_r8a_input_snapshot"
    hashes={}
    for partition in SOURCES:
        folder=snapshot/partition
        receipt=folder/"recovery_receipt.json"
        info=json.loads(receipt.read_text())
        paths=locations[partition]
        if (info["records"]!=len(paths) or
                {p.name for p in folder.glob("*.psv")}!={p.name for p in paths}):
            raise ValueError("Snapshot does not match the exact frozen inventory")
        hashes[partition]=sha(receipt)
        locations[partition]=[folder/p.name for p in paths]
    return hashes


def run(root,command,run_name,use_snapshot):
    output_base=(root/"outputs").resolve()
    output=(output_base/run_name).resolve()
    if output.parent!=output_base or not output.name.startswith("trace_r8a_"):
        raise ValueError("Use a new trace_r8a_* directory under the authorized research outputs")
    state,location,stats=digest_for(root)
    if use_snapshot:
        state["source_snapshot_receipts"]=snapshot_paths(root,location)
    if shutil.disk_usage(output_base).free<MIN_FREE:
        raise OSError("R8A requires at least 15 GiB free in research outputs")
    identity=output/"execution.json"
    receipt=output/"preflight.json"
    if command=="preflight":
        output.mkdir()
        identity.write_text(json.dumps(state,indent=2),encoding="utf-8")
        folder=output/"development"
        folder.mkdir()
        paths=location["development"][:32]
        load_cohort(paths,stats,folder)
        with np.load(folder/"persistence.npz",allow_pickle=False) as z:
            data=z["statistics"]
            assert (data[...,6:]==0).all()
            assert z["flows"].shape==(2,5,32)
        saved=sha(folder/"persistence.npz")
        load_cohort(paths,stats,folder)
        assert sha(folder/"persistence.npz")==saved
        sentinel(root,paths,stats,folder)
        if not (folder/"fresh_sentinel.csv").is_file():
            raise ValueError("Development sentinel failed")
        receipt.write_text(json.dumps(dict(status="development_preflight_passed",development_patients=32,
                            execution_sha256=sha(identity),resumable_atomic_chunks=True,
                            free_storage_bytes=shutil.disk_usage(output).free),indent=2),encoding="utf-8")
        print("R8A development preflight passed",flush=True)
        return
    if json.loads(identity.read_text(encoding="utf-8"))!=state or json.loads(receipt.read_text())["execution_sha256"]!=sha(identity):
        raise ValueError("Execution identity or preflight differs")
    folder=output/command
    folder.mkdir(exist_ok=True)
    paths=location[command]
    start=time.perf_counter()
    load_cohort(paths,stats,folder)
    with np.load(folder/"persistence.npz",allow_pickle=False) as f:
        ref=f["statistics"]
    source=root/"outputs"/SOURCES[command]
    for name in MODELS:
        for seed in SEEDS:
            dest=folder/f"{name}_{seed}.npy"
            if dest.exists():
                continue
            filename=f"{name}_{seed}_patient_stats.npz"
            a=archive_array(source/"local"/filename,state["archive_sha256"][f"{command}/{filename}"],ref)
            tmp=dest.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.save(stream,a,allow_pickle=False)
            os.replace(tmp,dest)
            print(command,"verified learned",name,seed,flush=True)
    sentinel(root,paths,stats,folder)
    (folder/"completed.json").write_text(json.dumps(dict(patients=len(paths),seconds=time.perf_counter()-start)),
                                        encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("mode",choices=("preflight","internal","external"))
    parser.add_argument("run_name")
    parser.add_argument("--snapshot",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(),args.mode,args.run_name,args.snapshot)
