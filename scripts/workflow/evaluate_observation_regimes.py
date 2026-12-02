import hashlib,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from audit_inputs import configured_path,root,here,protected,write
from evaluate_common48 import bound_paths,frozen_models,load_one,H
from trace.physionet2019.data import read_psv
from trace.physionet2019.policy import model_values

@torch.no_grad()
def run():
    torch.set_num_threads(3)
    archive,loc,stats=bound_paths(configured_path("TRACE_REPLAY_ROOT"))
    previous=json.loads((protected/"r10-common48-evaluation-contract-v3.json").read_text())
    digest=hashlib.sha256((protected/"r10-development.json").read_bytes()).hexdigest()
    fit=frozen_models(protected,digest)["direct48"]
    assert [r for _,r in fit]==previous["selected_fits"]["direct48"]
    history=np.asarray(previous["historical_support"],bool)
    with ThreadPoolExecutor(max_workers=8) as pool:
        den=[]
        for raw in pool.map(read_psv,loc["development"]):
            observed=np.isfinite(model_values(raw,stats))
            t=np.arange(3,len(raw)-48)
            if len(t): den.extend(observed[t[:,None]+np.arange(-3,1)].mean((1,2)))
    quartile=np.quantile(den,[.25,.5,.75])
    write("TRACE_OBSERVATION_REGIME_THRESHOLDS.csv",[["development_origins","q25","q50","q75"],[len(den),*quartile]])
    rows=[["system","regime","stratum","observed_endpoints","origins_contributing","direct_mae","point_mae","difference","signed_contribution","status"]]
    names={k:v for k,v in (("density",("Q1","Q2","Q3","Q4")),("age",("never","0-3 h","4-12 h",">12 h")),
                            ("category",("vitals","laboratory")))}
    for part in ("internal","external"):
        with np.load(archive/part/"persistence.npz",allow_pickle=False) as data:
            flow=data["flows"][1,H[-1]]
            counts=data["statistics"][1,H[-1],...,0].sum(0)
        use=history&(counts>=100)
        groups={k:np.zeros((len(v),4)) for k,v in names.items()}
        active=np.flatnonzero(flow)
        n=0
        batch=[]
        category=np.array([i>=7 for i in np.flatnonzero(use)],int)
        def consume():
            ctx,target,mask=map(np.concatenate,zip(*batch))
            t=torch.from_numpy(ctx)
            prediction=np.stack([m(t)[0].numpy()[:,-1,use] for m,_ in fit])
            d=abs(prediction-target).mean(0)
            age=ctx[:,-1,66:][:,use]
            point=np.where(age>=0,ctx[:,-1,:33][:,use],0)
            per=abs(point-target)
            density=np.searchsorted(quartile,ctx[:,:,33:66].mean((1,2)),side="left")
            labels={"density":np.broadcast_to(density[:,None],mask.shape),
                    "age":np.where(age<0,0,np.where(age<=3,1,np.where(age<=12,2,3))),
                    "category":np.broadcast_to(category,mask.shape)}
            for key,group in groups.items():
                for j in range(len(group)):
                    eligible=mask&(labels[key]==j)
                    group[j]+=[eligible.sum(),eligible.any(1).sum(),d[eligible].sum(),per[eligible].sum()]
            batch.clear()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i,(x,y,m,_) in zip(active,pool.map(lambda i:load_one(loc[part][i],stats),active)):
                t=np.arange(3,len(y)-48)
                assert len(t)==flow[i]
                batch.append((x[t[:,None]+np.arange(-3,1)],y[t+48][:,use],m[t+48][:,use]))
                n+=len(t)
                if n>=512: consume(); n=0
        if batch:consume()
        ref=groups["density"].sum(0)
        assert ref[0]==counts[use].sum()
        for key,group in groups.items():
            np.testing.assert_allclose(group.sum(0)[[0,2,3]],ref[[0,2,3]],atol=.12,rtol=0.)
            for label,(n,o,d,b) in zip(names[key],group):
                if n: rows.append([part,key,label,int(n),int(o),d/n,b/n,(d-b)/n,(d-b)/ref[0],"descriptive"])
        print("Observation-regime check complete",part,flush=True)
    write("TRACE_OBSERVATION_REGIME_ANALYSIS.csv",rows)
if __name__=="__main__":run()
