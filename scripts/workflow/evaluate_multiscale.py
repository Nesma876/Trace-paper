import hashlib,json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from audit_inputs import configured_path,root,here,protected,a,read,write
from evaluate_common48 import bound_paths,frozen_models,load_one,recursive_forecast,reference_forecast,HORIZONS,H,paired

MODELS=("persistence","rolling4","damped","control1_nll","control1_rollout","aligned_recursive","direct48")
SEEDS=(17,23,31)
LAGS=(1,4,8,12)
METRICS=("endpoint","prefix",*LAGS)
N=50000

def kernels(p,y,m):
    out=[]
    for h in HORIZONS:
        for metric in METRICS:
            if metric=="endpoint":
                dp,dy,ok=p[:,h-1:h],y[:,h-1:h],m[:,h-1:h]
            elif metric=="prefix":
                dp,dy,ok=p[:,:h],y[:,:h],m[:,:h]
            else:
                dp=p[:,metric:h]-p[:,:h-metric]
                dy=y[:,metric:h]-y[:,:h-metric]
                ok=m[:,metric:h]&m[:,:h-metric]
            result=[ok.sum(1),np.where(ok,abs(dp-dy),0).sum(1)]
            if isinstance(metric,int):
                result.extend(np.where(ok,val,0).sum(1) for val in (abs(dp),abs(dy),dp-dy))
            else:
                result.extend([np.zeros_like(result[0])]*3)
            out.append(np.stack(result,axis=-1))
    return np.stack(out,axis=1).reshape(len(y),3,len(METRICS),33,5)

def estimate(errors,counts):
    nv=counts.sum(0)
    npat=counts.sum(1)
    valid=npat>0
    return np.array([(errors.sum(0)/nv).mean(),
            (errors.sum(1)[valid]/npat[valid]).mean(),errors.sum()/counts.sum()])

def seed_indices():
    return np.random.default_rng(746126).integers(3,size=(N,3))

def endpoint_inference(delta,count,seed_draws,partition):
    draws=[]
    rng=np.random.default_rng(94301 + (partition=="external"))
    n=len(count)
    cnt=count.sum(1)
    u=cnt>0
    joint=np.column_stack([count,*delta, cnt, u.astype(float),
                          delta.sum(2).T, np.divide(delta.sum(2),cnt,where=u,
                          out=np.zeros_like(delta.sum(2))).T])
    j=count.shape[1]; ix=np.arange(128)[:,None]
    for i in range(0,N,128):
        b=min(N-i,128)
        w=rng.multinomial(n,np.full(n,1/n),size=b)
        r=w@joint
        a=r[:,j:4*j].reshape(b,3,j)/np.where(r[:,:j,None].transpose(0,2,1)>0,r[:,None,:j],np.nan)
        e=np.stack([a.mean(2),r[:,4*j+5:4*j+8]/r[:,4*j+1,None],r[:,4*j+2:4*j+5]/r[:,4*j,None]],axis=2)
        draws.append(e[ix[:b],seed_draws[i:i+b]].mean(1))
    return np.concatenate(draws)

@torch.no_grad()
def accumulate(paths,stats,flow,rate,fits):
    active=np.flatnonzero(flow)
    results=np.zeros((len(MODELS),3,len(active),3,len(METRICS),33,5))
    batch=[]
    size=0
    def consume():
        x,y,m,owners=map(np.concatenate,zip(*batch))
        unique,index=np.unique(owners,return_inverse=True)
        for k,name in enumerate(MODELS[3:],3):
            for seed,(model,_) in enumerate(fits[name]):
                ctx=torch.from_numpy(x)
                p=(model(ctx) if name=="direct48" else recursive_forecast(model,ctx,48))[0].numpy()
                val=kernels(p,y,m)
                for j,u in enumerate(unique):
                    results[k,seed,u]+=val[index==j].sum(0)
        batch.clear()
    leads=np.arange(1,49)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for j,(i,(x,y,m,_)) in enumerate(zip(active,pool.map(lambda i:load_one(paths[i],stats),active))):
            t=np.arange(3,len(y)-48)
            assert len(t)==flow[i]
            target=y[t[:,None]+leads]; mask=m[t[:,None]+leads]
            for k,name in enumerate(MODELS[:3]):
                p=np.stack([reference_forecast(y[:o+1],m[:o+1],leads,variant=name,damping=rate) for o in t])
                results[k,:,j]=kernels(p,target,mask).sum(0)
            batch.append((x[t[:,None]+np.arange(-3,1)],target,mask,np.full(len(t),j)))
            size+=len(t)
            if size>=256: consume(); size=0
    if batch: consume()
    return results

def run():
    torch.set_num_threads(4)
    previous=json.loads((protected/"r10-common48-evaluation-contract-v3.json").read_text())
    digest=hashlib.sha256((protected/"r10-development.json").read_bytes()).hexdigest()
    fits=frozen_models(protected,digest)
    assert all([meta for _,meta in fs]==previous["selected_fits"][name] for name,fs in fits.items())
    support=np.asarray(previous["historical_support"],bool)
    archive,paths,stats=bound_paths(configured_path("TRACE_REPLAY_ROOT"))
    rate=json.loads((protected/"r11-damping-freeze.json").read_text())["rate"]
    historical={(v["partition"],v["model"],int(v["horizon"]),v["metric"]):float(v["macro"]) for v in read(a/"R10_COMMON48_SCORES.csv")}
    for part in ("internal","external"):
        with np.load(archive/part/"persistence.npz",allow_pickle=False) as data:
            flow=data["flows"][1,H[-1]]
        suffix=configured_path("TRACE_CACHE_DIR")/f"protected-final-sufficient-{part}.npz"
        if suffix.exists():
            with np.load(suffix,allow_pickle=False) as f: r=f["aggregates"]
        else:
            r=accumulate(paths[part],stats,flow,rate,fits)
            assert np.array_equal(r[...,0],np.broadcast_to(r[0,0,...,0],r[...,0].shape))
            np.savez_compressed(root/suffix.name,aggregates=r)
        levels=[["system","horizon","configuration","estimand","score","difference_vs_persistence","patients","origins_eligible","observations","variables"]]
        change=[["system","horizon","lag","configuration","score","difference_vs_persistence","patients","origins_eligible","pairs","variables","ci_low","ci_high"]]
        dynamics=[["system","horizon","lag","configuration","predicted_abs_increment","observed_abs_increment","signed_error","absolute_error"]]
        for j,h in enumerate(HORIZONS):
            cnt=r[0,0,:,j,0,:,0].sum(0)
            for k,metric in enumerate(METRICS):
                count=r[0,0,:,j,k,:,0]
                keep=support&(count.sum(0)>=100)
                if isinstance(metric,int): keep &= cnt>=100
                if not keep.any(): continue
                count=count[:,keep]
                base=estimate(r[0,0,:,j,k,:,1][:,keep],count)
                for i,name in enumerate(MODELS):
                    values=r[i,:,:,j,k][:,:,keep]
                    point=np.mean([estimate(x[...,1],count) for x in values],axis=0)
                    if metric in ("endpoint",1):
                        m="state" if metric=="endpoint" else "dynamic"
                        np.testing.assert_allclose(point[0],historical[part,name,h,m],atol=5e-6,rtol=0)
                    support_counts=[int((count.sum(1)>0).sum()),int(flow.sum()),int(count.sum()),int(keep.sum())]
                    if metric=="prefix":
                        for cat,x,b in zip(("macro","patient_balanced","observation_weighted"),point,base):
                            levels.append([part,h,name,cat,x,x-b,*support_counts])
                    if isinstance(metric,int):
                        if i==0: lo=hi=0.
                        else:
                            g=values[:1] if i<3 else values
                            ref=np.stack([r[0,0,:,j,k,:,1][:,keep],count],axis=-1)
                            q=paired(g[...,[1,0]],ref,draws=2000,minimum=100,seed_resample=i>=3)
                            lo,hi=np.nanquantile(q,[.025,.975])
                        change.append([part,h,metric,name,point[0],point[0]-base[0],*support_counts,lo,hi])
                        act=[np.mean([estimate(x[...,c],count)[0] for x in values]) for c in (2,3,4)]
                        dynamics.append([part,h,metric,name,*act,point[0]])
                    if metric=="endpoint" and h==48 and name=="direct48":
                        new=values[...,1]
                        old=r[0,0,:,j,k,:,1][:,keep]
                        samples=endpoint_inference(new-old,count,seed_indices(),part)
                        effect=point-base
                        count_rows=[["system","estimand","direct","point","difference","pointwise_low","pointwise_high","adjusted_low","adjusted_high","patients","origins_eligible","observations","variables","finite_draws"]]
                        for jj,estimand in enumerate(("macro","patient_balanced","observation_weighted")):
                            arr=samples[:,jj]
                            bounds=np.nanquantile(arr,[.025,.975,.05/12,1-.05/12])
                            count_rows.append([part,estimand,point[jj],base[jj],effect[jj],*bounds,*support_counts,int(np.isfinite(arr).sum())])
                        write(f"TRACE_WEIGHTING_REPLAY_{part}.csv",count_rows)
                        w=np.stack([1/(count.sum(0)*count.shape[1])+np.zeros_like(count),
                              np.divide(np.ones_like(count),count.sum(1)[:,None]*(count.sum(1)>0).sum(),where=count.sum(1)[:,None]>0,out=np.zeros_like(count)),
                              np.ones_like(count)/count.sum()])
                        v=((new-old).mean(0)[None]*w).sum(1)
                        np.testing.assert_allclose(v.sum(1),effect,atol=1e-12)
                        write(f"TRACE_WEIGHTING_EXACT_VARIABLES_{part}.csv",[["variable","macro","patient_balanced","observation_weighted","observed_cells"],
                              *[[key,*v[:,ii],int(count[:,ii].sum())] for ii,key in enumerate(np.array(stats["features"])[keep])]])
        for name,val in (("TRACE_PREFIX_LEVEL_RESULTS",levels),("TRACE_MULTISCALE_DYNAMIC_RESULTS",change),("TRACE_TEMPORAL_VARIATION_DIAGNOSTICS",dynamics)):
            write(f"{name}_{part}.csv",val)
        print(part,"multiscale and weighting completed",flush=True)
if __name__=="__main__":
    run()
