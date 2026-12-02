"""Expanded Gaussian-reference evaluation only. Learned ensemble calibration is separate."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from clinical_manifest import sha
from protected_storage import protected_root
from probabilistic_persistence import sample
from benchmark_execution import HORIZONS, load_one
from benchmark_replay import bound_paths
from probability_scores import score


def run(source, root):
    torch.set_num_threads(4)
    archived, locations, stats = bound_paths(source)
    marginal=HERE.parent/"gaussian_persistence_parameters.csv"
    factors=HERE.parent/"gaussian_joint_factors.json"
    with marginal.open(newline="") as stream:
        sd=np.array([float(r["moment_sd"]) for r in csv.DictReader(stream)]).reshape(48,33)
    frozen=json.loads(factors.read_text())
    pair=tuple(np.array(frozen[k]) for k in ("temporal_cholesky","variable_cholesky"))
    frozen_contract={"size_per_system":300,"selection_seed":4317,"horizons":[4,12,24,48],
                     "streams":[4317,4973,5501,6211],"paths":200,
                     "params_sha256":sha(marginal),"factors_sha256":sha(factors),
                     "archive_sha256":sha(archived/"execution.json"),"code_sha256":sha(Path(__file__)),
                     "scope":"frozen Gaussian references; no learned ensemble or clinical calibration claim"}
    receipt=root/"r13-reference-contract.json"
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(frozen_contract,stream,indent=2)
    all_results={}
    for part in ("internal","external"):
        with np.load(archived/part/"persistence.npz",allow_pickle=False) as archive:
            flow=archive["flows"][1,HORIZONS.index(48)]
        rng=np.random.default_rng(4317)
        eligible=np.flatnonzero(flow)
        origins={int(i):int(rng.integers(3,3+flow[i])) for i in eligible}
        panel=sorted(rng.choice(eligible,min(len(eligible),300),replace=False))
        ctx, yy, mm=[],[],[]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i,(x,y,m,_) in zip(panel,pool.map(lambda i:load_one(locations[part][i],stats),panel)):
                if len(y)-51!=flow[i]:
                    raise ValueError("Panel origin support mismatch")
                t=origins[i]
                ctx.append(np.broadcast_to(np.where(x[t,66:]>=0,x[t,:33],0),sd.shape))
                yy.append(y[t+1:t+49])
                mm.append(m[t+1:t+49])
        x,y,m=map(np.stack,(ctx,yy,mm))
        levels=(.5,.8,.9,.95)
        rows=[]
        for h in frozen_contract["horizons"]:
            keep=m[:,:h]
            errors=(y-x)[:,:h][keep]
            sigma=np.broadcast_to(sd,x.shape)[:,:h][keep]
            z=torch.from_numpy(errors/sigma).double()
            cdf=torch.special.ndtr(z).numpy()
            hist=np.histogram(cdf,bins=np.linspace(0,1,11))[0]
            cutoffs=[float(torch.special.ndtri(torch.tensor((1+nom)/2,dtype=torch.float64))) for nom in levels]
            rows.append(dict(horizon=h,observations=int(keep.sum()),pit_deciles=hist.tolist(),
                             intervals=[{"nominal":nom,"coverage":float((abs(errors)<=q*sigma).mean()),
                                         "mean_width":float((2*q*sigma).mean())} for nom,q in zip(levels,cutoffs)]))
        scores={}
        for name,f in (("point",None),("gaussian",None),("correlated",pair)):
            stream_results=[]
            for stream in frozen_contract["streams"][:1 if name=="point" else 4]:
                chunks=[]
                for start in range(0,len(x),16):
                    sl=slice(start,start+16)
                    generator=np.random.default_rng(np.random.SeedSequence([stream,start]))
                    paths=sample(x[sl],sd*0 if name=="point" else sd,generator,1 if name=="point" else 200,f)
                    chunks.append(score(torch.from_numpy(paths),torch.from_numpy(y[sl]),torch.from_numpy(m[sl])))
                cell=np.concatenate(chunks)
                denom=np.stack((cell[...,2].sum(0),(cell[...,2]>0).sum(0)),1)
                stream_results.append(cell[...,:2].sum(0)/denom)
            arr=np.array(stream_results)
            scores[name]={"mean":arr.mean(0).tolist(),"stream_se":(arr.std(0,ddof=1)/math.sqrt(len(arr))).tolist()
                          if len(arr)>1 else None}
        all_results[part]={"eligible":len(eligible),"patients":len(panel),"marginal_calibration":rows,"scores":scores}
        print("R13 reference-only panel",part,len(panel),flush=True)
    with (root/"r13-reference-expanded-aggregates.json").open("x",encoding="utf-8") as stream:
        json.dump(all_results,stream,indent=2,allow_nan=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--authorized",action="store_true")
    parser.add_argument("--allowed-sid",action="append",default=[])
    a=parser.parse_args()
    root=protected_root(a.root,authorized=a.authorized,allowed_sids=a.allowed_sid,minimum_free_bytes=15*1024**3)
    run(a.source.resolve(),root)
