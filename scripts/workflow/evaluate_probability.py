import hashlib,json
from statistics import NormalDist
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import torch
from audit_inputs import configured_path,root,here,protected,a,read,write
from evaluate_common48 import bound_paths,frozen_models,load_one
from benchmark_execution import HORIZONS

def ndtr(x):
    return (0.5 * (1 + torch.erf(torch.from_numpy(x)/np.sqrt(2)))).numpy()

def moments(err,sd):
    z=err/sd
    crps=sd*(z*(2*ndtr(z)-1)+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))
    nll=(z*z+np.log(2*np.pi)+2*np.log(sd))/2
    coverage=abs(z)<=NormalDist().inv_cdf(.975)
    width=2*sd*NormalDist().inv_cdf(.975)
    return np.stack((crps,nll,coverage,width,ndtr(z)),axis=-1)

@torch.no_grad()
def run():
    torch.set_num_threads(4)
    receipt=json.loads((protected/"r13-reference-contract.json").read_text())
    archive,loc,stats=bound_paths(configured_path("TRACE_REPLAY_ROOT"))
    source=a.parent
    files=(source/"gaussian_persistence_parameters.csv",source/"gaussian_joint_factors.json",archive/"execution.json")
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]==[receipt[k] for k in ("params_sha256","factors_sha256","archive_sha256")]
    sd=np.array([float(r["moment_sd"]) for r in read(files[0])]).reshape(48,33)
    fac=json.loads(files[1].read_text())
    assert fac["features"]==stats["features"]
    lt,lv=(np.array(fac[k]) for k in ("temporal_cholesky","variable_cholesky"))
    rt,rv=lt@lt.T,lv@lv.T
    assert np.allclose(rt.diagonal(),1) and np.allclose(rv.diagonal(),1)
    digest=hashlib.sha256((protected/"r10-development.json").read_bytes()).hexdigest()
    fits=frozen_models(protected,digest)
    fit=fits["direct48"]
    previous=json.loads((protected/"r10-common48-evaluation-contract-v3.json").read_text())
    assert all([meta for _,meta in seq]==previous["selected_fits"][name] for name,seq in fits.items())
    proj=[["system","reference","projection","patients","nominal","analytic_coverage","paired_difference","pointwise_low","pointwise_high"]]
    marginal=[["system","model","seed","horizon","variable","observations","CRPS","NLL","coverage95","width95","mean_pit",*[f"pit_bin{i}" for i in range(10)]]]
    lead_one=[["system","model","seed","observations","CRPS","NLL","coverage95","width95","mean_pit"]]
    paired=[["system","contrast","difference","pointwise_low","pointwise_high","adjusted_low","adjusted_high","patients","draws"]]
    for part in ("internal","external"):
        with np.load(archive/part/"persistence.npz",allow_pickle=False) as data:
            flow=data["flows"][1,HORIZONS.index(48)]
        rng=np.random.default_rng(receipt["selection_seed"])
        valid=np.flatnonzero(flow)
        origins={int(i):int(rng.integers(3,3+flow[i])) for i in valid}
        ids=sorted(rng.choice(valid,receipt["size_per_system"],replace=False))
        ctx=[]; target=[]; mask=[]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i,(x,y,m,_) in zip(ids,pool.map(lambda i:load_one(loc[part][i],stats),ids)):
                assert len(y)-51==flow[i]
                t=origins[i]
                ctx.append(x[t-3:t+1]); target.append(y[t+1:t+49]); mask.append(m[t+1:t+49])
        x,y,m=map(np.stack,(ctx,target,mask))
        center=np.broadcast_to(np.where(x[:,-1,66:]>=0,x[:,-1,:33],0)[:,None],y.shape)
        predictions=[("Gaussian persistence","",center,np.broadcast_to(sd,y.shape))]
        for model,meta in fit:
            mu,logvar=model(torch.from_numpy(x))
            predictions.append(("direct48",meta["seed"],mu.numpy(),np.exp(.5*logvar.numpy().clip(-6,3))))
        first = [(name, seed, mu[:,0], sigma[:,0]) for name,seed,mu,sigma in predictions]
        from objective_alignment import prior
        for label in ("control1_nll","control1_rollout","aligned_recursive"):
            for model,meta in fits[label]:
                mu,lv=prior(model,torch.from_numpy(x))
                first.append((label,meta["seed"],mu.numpy(),np.exp(.5*lv.numpy().clip(-6,3))))
        for label,seed,mu,std in first:
            vals=moments(y[:,0]-mu,std)[m[:,0]]
            lead_one.append([part,label,seed,len(vals),*vals.mean(0)])
        for model,seed,mu,sigma in predictions:
            s=moments(y-mu,sigma)
            for h in (4,12,24,48):
                for i,name in [(-1,"all"),*enumerate(stats["features"])]:
                    k=s[:,:h] if i==-1 else s[:,:h,i]
                    include=m[:,:h] if i==-1 else m[:,:h,i]
                    vals=k[include]
                    if len(vals):
                        marginal.append([part,model,seed,h,name,len(vals),*vals.mean(0),*np.histogram(vals[:,4],bins=np.linspace(0,1,11))[0]])
        observed=m.sum((1,2))
        crps=np.stack([np.where(m,moments(y-mu,sigma)[...,0],0).sum((1,2))
                       for _,_,mu,sigma in predictions])
        delta=crps[1:]-crps[:1]
        point=delta.sum(1).mean()/observed.sum()
        rng=np.random.default_rng(9981)
        sr=np.random.default_rng(8723)
        idx=rng.integers(len(y),size=(2000,len(y)))
        seed=sr.integers(3,size=(2000,3))
        per_seed=(delta[:,idx].sum(2)/observed[idx].sum(1)).T
        draws=per_seed[np.arange(2000)[:,None],seed].mean(1)
        q=np.quantile(draws,[.025,.975,.0125,.9875])
        paired.append([part,"48 h direct minus Gaussian CRPS",point,*q,len(y),len(draws)])
        active=m.any((1,2))
        keep=m[active]
        for name,sign in (("mean",np.ones(48)),("alternating",(-1.)**np.arange(1,49))):
            coeff=keep*sign[None,:,None]
            w=coeff*sd
            vi=(w*w).sum((1,2))
            vc=np.einsum("ntv,ntv->n",w,rt@w@rv)
            e=(coeff*(y[active]-center[active])).sum((1,2))
            z=NormalDist().inv_cdf(.95)
            covered=[abs(e)<=z*np.sqrt(v) for v in (vi,vc)]
            delta=covered[1].astype(float)-covered[0]
            rr=np.random.default_rng(945321)
            lo,hi=np.quantile(delta[rr.integers(len(delta),size=(2000,len(delta)))].mean(1),[.025,.975])
            proj.append([part,"independent Gaussian",name,len(delta),.9,covered[0].mean(),"","",""])
            proj.append([part,"correlated Gaussian",name,len(delta),.9,covered[1].mean(),delta.mean(),lo,hi])
    write("TRACE_PROJECTION_ANALYTIC_RESULTS.csv",proj)
    write("TRACE_DIRECT_MARGINAL_PAIRED.csv",paired)
    write("TRACE_LEAD_ONE_CONDITIONAL_MARGINAL.csv",lead_one)
    write("TRACE_PROBABILISTIC_INFERENCE.csv",marginal)
    print("Analytic projections and direct marginal scores verified")
if __name__=="__main__": run()
