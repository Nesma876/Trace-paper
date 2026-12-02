import csv,json
import numpy as np
from audit_inputs import configured_path,root,protected,write
from evaluate_multiscale import MODELS,HORIZONS,LAGS,METRICS,endpoint_inference,estimate,seed_indices,paired

def run():
    prev=json.loads((protected/"r10-common48-evaluation-contract-v3.json").read_text())
    hist=np.asarray(prev["historical_support"],bool)
    systems=("internal","external")
    results={}
    for part in systems:
        with np.load(configured_path("TRACE_CACHE_DIR")/f"protected-final-sufficient-{part}.npz",allow_pickle=False) as f:
            a=f["aggregates"]
        n=a[0,0,:,2,0,:,0].copy()
        delta=(a[-1,:,:,2,0,:,1]-a[0,:,:,2,0,:,1]).copy()
        results[part]=(n,delta)
        table=[["system","horizon","metric","direct","recursive","difference","ci_low","ci_high","finite_draws"]]
        for j,h in enumerate(HORIZONS):
            for k,metric in enumerate(METRICS[1:],1):
                c=a[0,0,:,j,k,:,0]
                keep=hist&(c.sum(0)>=100)
                if isinstance(metric,int): keep &= a[0,0,:,j,0,:,0].sum(0)>=100
                if not keep.any(): continue
                count=c[:,keep]
                d=a[-1,:,:,j,k,:,1][:,:,keep]
                r=a[MODELS.index("aligned_recursive"),:,:,j,k,:,1][:,:,keep]
                dscore=np.mean([estimate(x,count)[0] for x in d])
                rscore=np.mean([estimate(x,count)[0] for x in r])
                z=np.stack([np.zeros_like(count),count],axis=-1)
                g=np.stack((d-r,np.broadcast_to(count,d.shape)),axis=-1)
                draws=paired(g,z,draws=2000,minimum=100,seed_resample=True)
                finite=draws[np.isfinite(draws)]
                table.append([part,h,metric,dscore,rscore,dscore-rscore,*np.quantile(finite,[.025,.975]),len(finite)])
        write(f"TRACE_DIRECT_RECURSIVE_TEMPORAL_{part}.csv",table)
    common=hist.copy()
    for c,_ in results.values(): common &= c.sum(0)>=100
    draws=seed_indices()
    samples=[]; points=[]
    for part in systems:
        c,d=results[part]
        points.append(np.mean([estimate(x[:,common],c[:,common])[0] for x in d]))
        samples.append(endpoint_inference(d[:,:,common],c[:,common],draws,part)[:,0])
    contrast=samples[1]-samples[0]
    write("TRACE_SYSTEM_INTERACTION.csv",[["common_variables","delta_a","delta_b","b_minus_a","ci_low","ci_high","finite_draws","status"],
         [int(common.sum()),*points,points[1]-points[0],*np.nanquantile(contrast,[.025,.975]),int(np.isfinite(contrast).sum()),"exploratory noncausal"]])
if __name__=="__main__":run()
