"""Horizon-specific point-reference evaluation on verified R8A origins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from evaluate_common48 import H, HORIZONS, aggregate, bound_paths, load_one, paired, save_json, sha
from protected_storage import protected_root


def predictions(x,y,m,t,h,rate):
    observed=np.where(m,y,0.)
    count=np.vstack((np.zeros((1,y.shape[1])),m.cumsum(0)))
    total=np.vstack((np.zeros((1,y.shape[1])),observed.cumsum(0,dtype=np.float64)))
    start=t-3
    end=t+1
    last=np.where(x[t,66:]>=0,x[t,:33],0).astype(float)
    recent_count=count[end]-count[start]
    recent=np.divide(total[end]-total[start],recent_count,out=last.copy(),where=recent_count>0)
    mean=np.divide(total[end],count[end],out=last.copy(),where=count[end]>=2)
    lead=np.arange(1,h+1)
    damped=last[:,None]+(-np.expm1(-rate*lead[None,:,None]))*(mean-last)[:,None]
    return np.broadcast_to(last[:,None],damped.shape),np.broadcast_to(recent[:,None],damped.shape),damped


def run(source,root):
    start=time.monotonic()
    archive,paths,stats=bound_paths(source)
    receipt=root/"r11-damping-freeze.json"
    rate=json.loads(receipt.read_text())["rate"]
    contract=root/"r14-horizon-baselines-contract.json"
    save_json(contract,{"r11_selection_sha256":sha(receipt),"source_sha256":sha(archive/"execution.json"),
                        "code_sha256":sha(Path(__file__)),
                        "scope":"horizon-specific eligible origins, no subgroup; paired pointwise 95% intervals",
                        "horizons":HORIZONS,"minimum_endpoint":100,"minimum_adjacent_pairs":100,"draws":2000})
    for part in ("internal","external"):
        with np.load(archive/part/"persistence.npz",allow_pickle=False) as f:
            reference=f["statistics"][0,H].transpose(1,0,2,3)[...,[1,0,3,2]]
            flow=f["flows"][0,H].T
        values=np.zeros((3,*reference.shape))
        density=np.zeros((len(flow),len(HORIZONS)))
        observed=np.zeros((len(flow),len(HORIZONS)),dtype=int)
        ids=np.flatnonzero(flow[:,0])
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i,(x,y,m,_) in zip(ids,pool.map(lambda i:load_one(paths[part][i],stats),ids)):
                for j,h in enumerate(HORIZONS):
                    t=np.arange(3,len(y)-h)
                    if len(t)!=flow[i,j]:
                        raise ValueError("Historical horizon-specific eligibility differs")
                    if not len(t):
                        continue
                    idx=t[:,None]+np.arange(1,h+1)
                    target,mask=y[idx],m[idx]
                    density[i,j]=x[t,33:66].mean(1).sum()
                    observed[i,j]=mask.sum()
                    adj=mask[:,1:] & mask[:,:-1]
                    dy=np.diff(target,axis=1)
                    for k,forecast in enumerate(predictions(x,y,m,t,h,rate)):
                        values[k,i,j,:,0]=np.where(mask[:,-1],abs(forecast[:,-1]-target[:,-1]),0).sum(0)
                        values[k,i,j,:,1]=mask[:,-1].sum(0)
                        values[k,i,j,:,2]=np.where(adj,abs(np.diff(forecast,axis=1)-dy),0).sum((0,1))
                        values[k,i,j,:,3]=adj.sum((0,1))
        np.testing.assert_array_equal(values[0,...,1::2],reference[...,1::2])
        np.testing.assert_allclose(values[0,...,::2],reference[...,::2],rtol=5e-6,atol=2e-6)
        values[0]=reference
        rows=[]
        for j,h in enumerate(HORIZONS):
            include=flow[:,j]>0
            counts=flow[include,j]
            b=reference[include,j]
            for metric,col in (("state",slice(0,2)),("dynamic",slice(2,4))):
                keep=(b[...,1].sum(0)>=100)
                ref=b[:,keep,col]
                for k,model in enumerate(("persistence","rolling4","damped")):
                    method=values[k,include,j][:,keep,col]
                    estimate=aggregate(method)["variable_macro"]
                    base=aggregate(ref)["variable_macro"]
                    intervals=paired(method[None],ref,draws=2000,minimum=100,seed_resample=False)
                    finite=intervals[np.isfinite(intervals)]
                    rows.append(dict(partition=part,horizon=h,metric=metric,model=model,macro=estimate,
                                     persistence=base,difference=estimate-base,
                                     interval=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None,
                                     patients=int(include.sum()),origins=int(counts.sum()),
                                     mean_origin_density=float(density[include,j].sum()/counts.sum()),
                                     target_missing_fraction=float(1-observed[include,j].sum()/(counts.sum()*h*33)),
                                     variables=len(aggregate(ref)["supported_variables"]),finite_draws=len(finite)))
        save_json(root/f"r14-horizon-{part}-aggregates.json",
                  {"contract_sha256":sha(contract),"rows":rows,"elapsed_seconds":time.monotonic()-start})
        print("R14 reference-only horizon-specific",part,"verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--authorized",action="store_true")
    parser.add_argument("--allowed-sid",action="append",default=[])
    a=parser.parse_args()
    root=protected_root(a.root,authorized=a.authorized,allowed_sids=a.allowed_sid,minimum_free_bytes=15*1024**3)
    run(a.source.resolve(),root)
