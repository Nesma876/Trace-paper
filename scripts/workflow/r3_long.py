"""Frozen common-48 development panel and multi-seed stochastic validation."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from simulation_support import density_tier, peak_rss_mib, validation_data, write_rows
from stochastic_rollout import BUDGETS, STREAMS, load_models, persistence, points, trajectories
from validate_frozen_rssm import verified_data_root

HOURS = (4,12,24,48)
SEEDS = (17,23,31,43,59)


def panel(patients):
    rng=np.random.default_rng(4317)
    candidates=[]
    for x,y,m,_ in patients:
        if len(x)>=52:
            t=int(rng.integers(3,len(x)-48))
            candidates.append((x[t-3:t+1],y[t+1:t+49],m[t+1:t+49]))
    density=density_tier([x[:,33:66].mean() for x,_,_ in candidates])
    selected=np.concatenate([rng.choice(np.flatnonzero(density==d),16,replace=False) for d in range(3)])
    args=tuple(torch.as_tensor(np.stack(values)) for values in zip(*(candidates[i] for i in selected)))
    return (*args,density[selected])


def proper_scores(paths,y,mask):
    values=paths[:,mask].double()
    target=y[mask].double()
    scores={}
    kmax=len(paths)
    # Compute one pair-distance matrix per observed trajectory, then score
    # every nested prefix without recomputing distances.
    energy=np.zeros((len(BUDGETS),))
    patients=0
    for samples,t,observed in zip(paths.transpose(0,1),y,mask):
        if not observed.any():
            continue
        a=samples[:,observed].double()
        d=torch.cdist(a,a)
        d.diagonal().zero_()
        error=(a-t[observed]).norm(dim=1)
        for i,k in enumerate(BUDGETS):
            energy[i]+=float((error[:k].mean()-.5*d[:k,:k].mean())/math.sqrt(a.shape[1]))
        patients+=1
    assert kmax==BUDGETS[-1] and patients>0
    for i,k in enumerate(BUDGETS):
        v=values[:k]
        ordered=v.sort(0).values
        rank=2*torch.arange(k,dtype=v.dtype)-k+1
        crps=(v-target).abs().mean(0)-(rank[:,None]*ordered).sum(0)/(k*k)
        lo,hi=v.quantile(v.new_tensor([.025,.975]),dim=0)
        scores[k]=dict(crps=float(crps.mean()),energy=energy[i]/patients,
                       coverage95=float(((target>=lo)&(target<=hi)).double().mean()),
                       width95=float((hi-lo).mean()))
    return scores


def macro(values,count,support):
    return float((values[support]/count[support]).mean()) if support.any() else math.nan


def deterministic_statistics(p,y,m):
    endpoint=m[:,-1]
    pairs=m[:,1:] & m[:,:-1]
    residual=(p[:,-1]-y[:,-1]).abs()
    d,dref=p.diff(dim=1),y.diff(dim=1)
    return (endpoint.numpy(),(residual*endpoint).numpy(),pairs.sum(1).numpy(),
            ((d-dref).abs()*pairs).sum(1).numpy())


def comparison(p,y,m):
    n,a,dn,da=deterministic_statistics(p,y,m)
    n,a,dn,da=[v.sum(0) for v in (n,a,dn,da)]
    pairs=m[:,1:] & m[:,:-1]
    def var(v):
        safe=torch.where(pairs,v,0).double()
        count=pairs.sum((0,1)).clamp_min(1)
        return (safe.square().sum((0,1))/count-(safe.sum((0,1))/count).square()).numpy()
    pd,yd=var(p.diff(dim=1)),var(y.diff(dim=1))
    valid=(dn>=8)&(yd>1e-12)
    return dict(state_macro_mae=macro(a,n,n>=8),dynamic_macro_mae=macro(da,dn,dn>=8),
                change_variance_ratio=float((pd[valid]/yd[valid]).mean()) if valid.any() else math.nan,
                endpoint_cells=int(n.sum()),pairs=int(dn.sum()),variables=int((n>=8).sum()))


def paired_bootstrap(det,base):
    rng=np.random.default_rng(4317)
    rows=[]
    for (model,h),fits in det.items():
        n,err,dn,de=map(np.stack,zip(*fits))
        bn,be,bdn,bde=base[h]
        assert np.all(n==bn) and np.all(dn==bdn)
        for metric,amount,count in (("state_macro_mae",err-be,n),("dynamic_macro_mae",de-bde,dn)):
            support=count[0].sum(0)>=8
            if not support.any():
                continue
            point=(amount.sum(1)[:,support]/count.sum(1)[:,support]).mean()
            diffs=[]
            for _ in range(2000):
                seed=rng.integers(0,len(fits),len(fits))
                patient=rng.integers(0,len(bn),len(bn))
                numerator=amount[seed][:,patient].sum(1)[:,support]
                denominator=count[seed][:,patient].sum(1)[:,support]
                if (denominator>0).all():
                    diffs.append(float((numerator/denominator).mean()))
            lo,hi=np.quantile(diffs,[.025,.975]) if diffs else (math.nan,math.nan)
            rows.append(dict(model=model,horizon=h,metric=metric,mean_difference=point,
                             ci_low=lo,ci_high=hi,attempted=2000,finite=len(diffs),
                             undefined=2000-len(diffs),variables=int(support.sum()),
                             undefined_reason="resampled fixed-support variable without observations" if len(diffs)<2000 else ""))
    return rows


@torch.no_grad()
def run(root,out):
    data,stats=verified_data_root(root)
    patients,_=validation_data(root,data,stats)
    x,y,m,density=panel(patients)
    convergence,rollout_rows,variables=[],[],[]
    paired={}
    base={}
    baseline=persistence(x,48)
    for h in (1,*HOURS):
        base[h]=deterministic_statistics(baseline[:,:h],y[:,:h],m[:,:h])
        for tier in (-1,0,1,2):
            sel=density==tier if tier>=0 else np.ones(len(x),dtype=bool)
            rollout_rows.append(dict(model="persistence",seed="",horizon=h,density=tier,mode="deterministic",
                                     **comparison(baseline[sel,:h],y[sel,:h],m[sel,:h])))
    start=time.perf_counter()
    for seed in SEEDS:
        if time.perf_counter()-start>1800:
            break
        seed_rows=[]
        for name,model in load_models(root,seed):
            det=trajectories(name,model,x,48)
            for h in (1,*HOURS):
                paired.setdefault((name,h),[]).append(deterministic_statistics(det[:,:h],y[:,:h],m[:,:h]))
                for tier in (-1,0,1,2):
                    sel=density==tier if tier>=0 else np.ones(len(x),dtype=bool)
                    rollout_rows.append(dict(model=name,seed=seed,horizon=h,density=tier,mode="deterministic",
                                             **comparison(det[sel,:h],y[sel,:h],m[sel,:h])))
            for stream in STREAMS:
                clock=time.perf_counter()
                paths=trajectories(name,model,x,48,draws=200,generator=torch.Generator().manual_seed(stream))
                sampling=time.perf_counter()-clock
                for h in HOURS:
                    score_clock=time.perf_counter()
                    s,t,mask=paths[:,:,:h],y[:,:h],m[:,:h]
                    proper=proper_scores(s,t,mask)
                    for budget in BUDGETS:
                        p=s[:budget]
                        values={**proper[budget], "mc_mean_state_macro_mae":comparison(p.mean(0),t,mask)["state_macro_mae"]}
                        ordinary=points(p,t,mask)
                        values.update(individual_dynamic_mae=ordinary["dynamic_mae"],
                                      stochastic_variance_ratio=ordinary["variance_ratio"],
                                      stochastic_lag1=ordinary["lag1_correlation"])
                        values.update(mc_mean_variance_ratio=points(p.mean(0),t,mask)["variance_ratio"])
                        for metric,value in values.items():
                            seed_rows.append(dict(model=name,seed=seed,horizon=h,stream=stream,draws=budget,
                                                  metric=metric,value=value,patients=len(x),cells=int(mask.sum()),
                                                  sampling_seconds=sampling,scoring_seconds=""))
                    score_time=time.perf_counter()-score_clock
                    for row in seed_rows[-len(BUDGETS)*len(values):]:
                        row["scoring_seconds"]=score_time
                    if seed==17 and stream==STREAMS[0]:
                        for tier in (-1,0,1,2):
                            chosen=density==tier if tier>=0 else np.ones(len(x),dtype=bool)
                            for mode,q in (("mc_mean",s.mean(0)),("individual_paths",s)):
                                pred=q[...,chosen,:,:]
                                truth=t[chosen]
                                active=mask[chosen]
                                observed=active[:,1:] & active[:,:-1]
                                for j,var in enumerate(stats["features"]):
                                    use=observed[...,j]
                                    if use.sum()<8:
                                        continue
                                    truth_delta=truth[...,j].diff(dim=-1)[use]
                                    v=float(truth_delta.var(unbiased=False))
                                    if v<=1e-12:
                                        continue
                                    dif=pred[...,j].diff(dim=-1)[...,use]
                                    variables.append(dict(model=name,seed=seed,stream=stream,horizon=h,density=tier,
                                                          mode=mode,variable=var,pairs=int(use.sum()),
                                                          variance_ratio=float(dif.var(dim=-1,unbiased=False).mean())/v,
                                                          dynamic_mae=float((dif-truth_delta).abs().mean())))
                print(seed,name,stream,f"{sampling:.2f}s sampling",flush=True)
        convergence.extend(seed_rows)
        write_rows(out,f"R3_streams_seed{seed}.csv",seed_rows)
        print("Completed seed",seed,"elapsed",time.perf_counter()-start,flush=True)
    write_rows(out,"R3_long_horizon_convergence.csv",convergence)
    write_rows(out,"R3_rollout_comparison.csv",rollout_rows)
    write_rows(out,"R3_variable_smoothing.csv",variables)
    write_rows(out,"R2_paired_panel_comparison.csv",paired_bootstrap(paired,base))
    seed_table=[]
    keys=sorted({(r["model"],r["seed"],r["horizon"],r["metric"]) for r in convergence})
    scores={}
    for row in convergence:
        ix=tuple(row[k] for k in ("model","seed","horizon","metric","draws"))
        scores.setdefault(ix,[]).append(row["value"])
    for model,seed,h,metric in keys:
        previous=None
        for k in BUDGETS:
            z=np.array(scores[model,seed,h,metric,k])
            mean,sem=z.mean(),z.std(ddof=1)/2
            change=abs(mean-previous) if previous is not None else math.nan
            tol=.05 if "variance_ratio" in metric else .02
            seed_table.append(dict(model=model,seed=seed,horizon=h,metric=metric,draws=k,value=mean,mc_se=sem,
                                   change=change,tolerance=tol,passes="" if k!=200 else
                                   bool(np.isfinite(z).all() and sem<=tol and change<=tol)))
            previous=mean
    write_rows(out,"R3_seed_convergence.csv",seed_table)
    stability=[]
    for model,h,metric in sorted({(a,b,c) for a,_,b,c in keys}):
        final=[r for r in seed_table if (r["model"],r["horizon"],r["metric"],r["draws"])==(model,h,metric,200)]
        good=sum(r["passes"] for r in final)
        stability.append(dict(model=model,horizon=h,metric=metric,budget=200,seeds_passed=good,
                              seeds_evaluated=len(final),decision=("GO" if good==len(SEEDS) else
                              ("BLOCKED" if len(final)<len(SEEDS) else "NO-GO"))))
    write_rows(out,"R3_metric_stability_matrix.csv",stability)
    write_rows(out,"R3_compute_measurements.csv",[dict(elapsed_seconds=time.perf_counter()-start,peak_rss_mib=peak_rss_mib())])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(),args.output.resolve())
