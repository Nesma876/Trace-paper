import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from audit_inputs import configured_path,root,here,protected,write
from evaluate_common48 import bound_paths,load_one
from benchmark_execution import HORIZONS
from stochastic_rollout import load_models,trajectories

@torch.no_grad()
def run():
    torch.set_num_threads(4)
    reference=json.loads((protected/"r13-reference-contract.json").read_text())
    state=json.loads((protected/"r13-projection-contract.json").read_text())
    archive,loc,_stats=bound_paths(configured_path("TRACE_REPLAY_ROOT"))
    source=configured_path("TRACE_REPLAY_ROOT")
    for part in ("internal","external"):
        with np.load(archive/part/"persistence.npz",allow_pickle=False) as data:
            flow=data["flows"][1,HORIZONS.index(48)]
        rng=np.random.default_rng(reference["selection_seed"])
        valid=np.flatnonzero(flow)
        origins={int(i):int(rng.integers(3,3+flow[i])) for i in valid}
        ids=sorted(rng.choice(valid,reference["size_per_system"],replace=False))
        ctx=[]; target=[]; mask=[]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i,(x,y,m,_) in zip(ids,pool.map(lambda i:load_one(loc[part][i],_stats),ids)):
                assert len(y)-51==flow[i]
                t=origins[i]
                ctx.append(x[t-3:t+1]); target.append(y[t+1:t+49]); mask.append(m[t+1:t+49])
        x,y,m=map(np.stack,(ctx,target,mask))
        eligible=m.any((1,2))
        weights=np.stack((np.ones(48),(-1.)**np.arange(1,49)))
        truth=np.einsum("ntv,kt->nk",np.where(m,y,0),weights)
        for seed in (17,23,31,43,59):
            label=f"TRACE_PROJECTION_REPLICATION_{part}_{seed}.csv"
            if (root/label).exists(): continue
            model=next(m for name,m in load_models(source,seed) if name=="gru")
            rows=[["system","seed","stream","paths","projection","patients","nominal","coverage"]]
            for stream in reference["streams"][:2]:
                results={100:[],200:[]}
                for start in range(0,len(x),16):
                    sl=slice(start,start+16)
                    sub=int(np.random.SeedSequence([stream,start]).generate_state(1)[0])
                    paths=trajectories("gru",model,torch.from_numpy(x[sl]),48,draws=200,
                                       generator=torch.Generator().manual_seed(sub)).numpy()
                    values=np.einsum("sntv,kt->snk",np.where(m[sl][None],paths,0),weights)
                    for size in results:
                        lo,hi=np.quantile(values[:size],[.05,.95],axis=0)
                        results[size].append(((truth[sl]>=lo)&(truth[sl]<=hi))[eligible[sl]])
                for size,vals in results.items():
                    cov=np.concatenate(vals).mean(0)
                    for j,projection in enumerate(("mean","alternating")):
                        rows.append([part,seed,stream,size,projection,int(eligible.sum()),.9,cov[j]])
                        if size==200 and seed==state["seed"] and stream==state["stream"]:
                            saved=json.loads((protected/f"r13-projection-{part}-aggregate.json").read_text())
                            assert abs(saved["coverage"]["gru"][j]-cov[j])<1e-12
            write(label,rows)
            print("Projection replication",part,seed,flush=True)
if __name__=="__main__":run()
