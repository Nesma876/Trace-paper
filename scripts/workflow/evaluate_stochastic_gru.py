"""Expanded historical-GRU likelihood-free scoring on the frozen R13 reference panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_gaussian_references import HORIZONS, bound_paths, load_one, protected_root, score, sha
from stochastic_rollout import load_models, trajectories


def run(source,root):
    torch.set_num_threads(4)
    reference=root/"r13-reference-contract.json"
    contract=json.loads(reference.read_text())
    if (contract["size_per_system"],contract["paths"])!=(300,200):
        raise ValueError("Unexpected reference panel design")
    state={"reference_contract_sha256":sha(reference),"model":"frozen historical gru",
           "seeds":[17,23,31,43,59],"calibration":"per-ensemble PIT and empirical interval coverage on observed cells",
           "code_sha256":sha(Path(__file__))}
    manifest=root/"r13-gru-contract.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=state:
            raise ValueError("Expanded GRU contract changed")
    else:
        with manifest.open("x",encoding="utf-8") as handle:
            json.dump(state,handle,indent=2)
    archive,locations,stats=bound_paths(source)
    start=time.monotonic()
    levels=np.asarray([.5,.8,.9,.95])
    for part in ("internal","external"):
        with np.load(archive/part/"persistence.npz",allow_pickle=False) as saved:
            flow=saved["flows"][1,HORIZONS.index(48)]
        rng=np.random.default_rng(contract["selection_seed"])
        eligible=np.flatnonzero(flow)
        origins={int(i):int(rng.integers(3,3+flow[i])) for i in eligible}
        panel=sorted(rng.choice(eligible,contract["size_per_system"],replace=False))
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows=[]
            for i,(x,y,m,_) in zip(panel,pool.map(lambda i:load_one(locations[part][i],stats),panel)):
                if len(y)-51!=flow[i]:
                    raise ValueError("Frozen cohort and fresh origin eligibility differ")
                t=origins[i]
                rows.append((x[t-3:t+1],y[t+1:t+49],m[t+1:t+49]))
        ctx,y,m=map(torch.from_numpy,map(np.stack,zip(*rows)))
        for seed in state["seeds"]:
            path=root/f"r13-gru-{part}-{seed}-aggregate.json"
            if path.exists():
                if json.loads(path.read_text())["contract_sha256"]!=sha(manifest):
                    raise ValueError("Existing R13 aggregate contract mismatch")
                continue
            model=next(model for name,model in load_models(source,seed) if name=="gru")
            results=[]
            for stream in contract["streams"]:
                all_scores=[]
                count=np.zeros(4,dtype=np.int64)
                covered=np.zeros((4,len(levels)))
                widths=np.zeros_like(covered)
                pit=np.zeros((4,10),dtype=np.int64)
                rng=np.random.default_rng(np.random.SeedSequence([stream,seed,701]))
                for i in range(0,len(ctx),16):
                    sl=slice(i,i+16)
                    sub=int(np.random.SeedSequence([stream,i]).generate_state(1)[0])
                    paths=trajectories("gru",model,ctx[sl],48,draws=contract["paths"],
                                       generator=torch.Generator().manual_seed(sub))
                    all_scores.append(score(paths,y[sl],m[sl]))
                    for ix,h in enumerate(contract["horizons"]):
                        keep=m[sl,:h]
                        vals=paths[:,:,:h][:,keep].numpy()
                        truth=y[sl,:h][keep].numpy()
                        if not len(truth):
                            continue
                        q=np.quantile(vals,np.concatenate(((1-levels)/2,(1+levels)/2)),axis=0)
                        lo,hi=np.split(q,2,axis=0)
                        covered[ix]+=((truth>=lo)&(truth<=hi)).sum(1)
                        widths[ix]+=(hi-lo).sum(1)
                        cdf=(vals<truth).mean(0)+rng.random(len(truth))*(vals==truth).mean(0)
                        pit[ix]+=np.histogram(cdf,bins=np.linspace(0,1,11))[0]
                        count[ix]+=len(truth)
                scores=np.concatenate(all_scores)
                den=np.stack((scores[...,2].sum(0),(scores[...,2]>0).sum(0)),1)
                results.append(dict(stream=stream,scores=(scores[...,:2].sum(0)/den).tolist(),
                                    coverage=(covered/count[:,None]).tolist(),width=(widths/count[:,None]).tolist(),
                                    pit_deciles=pit.tolist(),observed_counts=count.tolist()))
            with path.open("x",encoding="utf-8") as handle:
                json.dump({"contract_sha256":sha(manifest),"streams":results,"levels":levels.tolist(),
                           "elapsed_seconds":time.monotonic()-start},handle,allow_nan=False)
            print("R13 GRU",part,seed,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--authorized",action="store_true")
    parser.add_argument("--allowed-sid",action="append",default=[])
    a=parser.parse_args()
    root=protected_root(a.root,authorized=a.authorized,allowed_sids=a.allowed_sid,minimum_free_bytes=15*1024**3)
    run(a.source.resolve(),root)
