"""Cohort and native-unit validation on Set A development only."""
import argparse
import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from audit_release import ROOT
from simulation_support import validation_data, write_rows
from stochastic_rollout import HORIZONS, inverse, load_models, persistence, trajectories
from r1ter_robustness import common_support, long_panel
from r3_long import SEEDS
from trace.physionet2019 import internal
from trace.physionet2019.schema import HEADER
from validate_frozen_rssm import verified_data_root

NATIVE_VARIABLES=("HR","MAP","Resp","O2Sat","Temp","Lactate","Creatinine")


def native_pair_table(predictions,y,mask,stats):
    rng=np.random.default_rng(4317)
    draws=2000
    n_seeds=len(SEEDS)
    sampling_seed=rng.integers(0,n_seeds,(draws,n_seeds))
    sampling_patient=rng.integers(0,len(y),(draws,len(y)))
    rows=[]
    for h,hour in enumerate(HORIZONS):
        for v in NATIVE_VARIABLES:
            j=stats["features"].index(v)
            obs=mask[:,h,j]
            n=int(obs.sum())
            if n<2:
                continue
            mu,sd=stats["means"][j],stats["stds"][j]
            observed=inverse(y[:,h,j],mu,sd)
            errors={k:np.where(obs,np.abs(inverse(p[:,:,h,j],mu,sd)-observed),0)
                    for k,p in predictions.items()}
            denominator=obs[sampling_patient].sum(1)
            valid=denominator>0
            for a,b in itertools.combinations(errors,2):
                delta=errors[a]-errors[b]
                dv=delta[sampling_seed[:,:,None],sampling_patient[:,None,:]].sum(-1).mean(-1)
                ci=np.quantile(dv[valid]/denominator[valid],[.025,.975])
                rows.append(dict(model_a=a,model_b=b,seeds=n_seeds,horizon=hour,variable=v,patients=n,
                                 observations=n,mae_a=errors[a].sum(1).mean()/n,mae_b=errors[b].sum(1).mean()/n,
                                 difference=delta.sum(1).mean()/n,ci_low=ci[0],ci_high=ci[1],
                                 attempted=draws,finite=int(valid.sum()),undefined=int((~valid).sum()),
                                 undefined_reason="no observed patient in paired draw" if not valid.all() else ""))
    return rows


def characterize(metrics,group):
    rows=[]
    for name,a in metrics.items():
        a=np.asarray(a)
        eligible=a[group]
        other=a[~group]
        a1,a0=eligible[np.isfinite(eligible)],other[np.isfinite(other)]
        sd=np.sqrt((a1.var(ddof=1)+a0.var(ddof=1))/2)
        row={"characteristic":name,"smd":(a1.mean()-a0.mean())/sd if sd>0 else ""}
        for label,data,observed in (("eligible",eligible,a1),("ineligible",other,a0)):
            q=np.quantile(observed,[.25,.5,.75]) if len(observed) else [math.nan]*3
            row.update({f"{label}_{k}":v for k,v in dict(n=len(data),percent=100*len(data)/len(a),
                       observed=len(observed),missing=len(data)-len(observed),mean=observed.mean(),
                       sd=observed.std(ddof=1),p25=q[0],median=q[1],p75=q[2]).items()})
        rows.append(row)
    return rows


@torch.no_grad()
def run(root,out):
    data,stats=verified_data_root(root)
    metrics={k:[] for k in ("Age","Gender","recorded_hours","SepsisLabel","initial_HR","initial_MAP")}
    original=internal.read_psv
    def read(path):
        a=original(path)
        for field in ("Age","Gender"):
            metrics[field].append(a[0,HEADER.index(field)])
        metrics["recorded_hours"].append(len(a))
        metrics["SepsisLabel"].append(a[:,HEADER.index("SepsisLabel")].max())
        for field in ("HR","MAP"):
            values=a[:,HEADER.index(field)]
            available=values[np.isfinite(values)]
            metrics["initial_"+field].append(available[0] if len(available) else math.nan)
        return a
    with patch.object(internal,"read_psv",read):
        patients,_=validation_data(root,data,stats)
    metrics["observation_density"]=[p[2].mean() for p in patients]
    metrics["missingness"]=[1-v for v in metrics["observation_density"]]
    metrics["eligible_origins_48"]=[max(0,len(p[0])-51) for p in patients]
    group=np.asarray(metrics["eligible_origins_48"])>0
    write_rows(out,"R4_cohort_characterization_development.csv",characterize(metrics,group))
    internal_archive=json.loads((ROOT/"statistics/internal/internal_ground_truth_signature.json").read_text())
    external_archive=json.loads((ROOT/"statistics/external/external_ground_truth_signature.json").read_text())
    support,count=common_support(patients)
    flow=[
        dict(partition="Set A validation",patients=len(patients),origins_all=sum(max(0,len(p[0])-7) for p in patients),
             eligible_48=int(group.sum()),origins_48=sum(metrics["eligible_origins_48"]),
             contributing_48=int((count[-1][:,support].sum(1)>0).sum()),primary_variables=int(support.sum()),
             provenance="development re-evaluation of masks only"),
        dict(partition="Set A internal historical",patients=internal_archive["patient_count"],origins_all=internal_archive["origin_count"],
             eligible_48=473,origins_48=8690,contributing_48=468,primary_variables=29,provenance="R0 archive verification"),
        dict(partition="Set B historical",patients=external_archive["patient_count"],origins_all=external_archive["origin_count"],
             eligible_48="",origins_48="",contributing_48="",primary_variables=29,
             provenance="archived intake and frozen mask; detailed flow pending held-out execution")
    ]
    write_rows(out,"R4_cohort_flow_validation.csv",flow)
    x,t,m=long_panel(patients)
    indices=np.asarray(HORIZONS)-1
    predictions={"persistence":np.broadcast_to(persistence(x,48)[:,indices].numpy(),(len(SEEDS),len(x),len(indices),33))}
    for seed in SEEDS:
        for name,model in load_models(root,seed):
            predictions.setdefault(name,[]).append(trajectories(name,model,x,48)[:,indices].double().numpy())
    predictions={k:np.asarray(p) for k,p in predictions.items()}
    write_rows(out,"R5_development_native_unit_results.csv",
               native_pair_table(predictions,t[:,indices].double().numpy(),m[:,indices].numpy(),stats))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(),args.output.resolve())
