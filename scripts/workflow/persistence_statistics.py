"""Masked, all-origin persistence on the R2 development cohort."""
import argparse
from pathlib import Path

import numpy as np

from simulation_support import validation_data, write_rows
from stochastic_rollout import HORIZONS
from r1ter_robustness import common_support
from validate_frozen_rssm import verified_data_root

MIN_PAIRS = 100


def sufficient(x,y,m,t,h):
    d=y.shape[-1]
    predict=np.where(x[t,2*d:]>=0,x[t,:d],0)
    observed=m[t+h]
    err=np.abs(predict-y[t+h])
    indices=t[:,None]+np.arange(1,h)
    pairs=m[indices] & m[indices+1]
    delta=(y[indices+1]-y[indices]).astype(np.float64)
    return np.stack((observed.sum(0),(err*observed).sum(0,dtype=np.float64),
                     pairs.sum((0,1)),(np.abs(delta)*pairs).sum((0,1)),
                     (delta*pairs).sum((0,1)),(delta**2*pairs).sum((0,1))))


def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)


def run(root,out):
    data,stats=verified_data_root(root)
    patients,_=validation_data(root,data,stats)
    density=np.concatenate([p[0][3:len(p[0])-4,33:66].mean(1) for p in patients])
    cut=np.quantile(density,[1/3,2/3])
    common,_=common_support(patients)
    summary,variables,flows=[],[],[]
    for scope in ("horizon_specific","fixed_48"):
        for h in HORIZONS:
            required=48 if scope=="fixed_48" else max(4,h)
            totals=np.zeros((4,6,33))
            contributions=np.zeros((4,33),dtype=int)
            patient_means=[]
            eligible=origins=0
            for x,y,m,_ in patients:
                t=np.arange(3,len(x)-required)
                if not len(t):
                    continue
                eligible+=1
                origins+=len(t)
                tier=np.searchsorted(cut,x[t,33:66].mean(1),side="right")
                all_rows=sufficient(x,y,m,t,h)
                totals[0]+=all_rows
                contributions[0]+=all_rows[0]>0
                if all_rows[0].sum():
                    patient_means.append(all_rows[1].sum()/all_rows[0].sum())
                for group in range(3):
                    rows=sufficient(x,y,m,t[tier==group],h)
                    totals[group+1]+=rows
                    contributions[group+1]+=rows[0]>0
            flows.append(dict(scope=scope,horizon=h,eligible=eligible,origins=origins,
                              observation_weighted_mae=totals[0,1].sum()/totals[0,0].sum(),
                              patient_balanced_mae=np.mean(patient_means),contributing=len(patient_means)))
            for tier,(n,ae,dn,da,ds,dss) in enumerate(totals,-1):
                support=(totals[0,0]>=100) & (common if scope=="fixed_48" else True)
                mae=divide(ae,n)
                dmae=divide(da,dn)
                tv=divide(dss,dn)-divide(ds,dn)**2
                state_ok=support & (n>=100)
                dynamic_ok=state_ok & (dn>=MIN_PAIRS)
                ratio_ok=dynamic_ok & (tv>1e-12)
                summary.append(dict(scope=scope,horizon=h,density=tier,observations=int(n.sum()),
                                    macro_mae=mae[state_ok].mean() if state_ok.any() else "",
                                    dynamic_mae=dmae[dynamic_ok].mean() if dynamic_ok.any() else "",
                                    variance_ratio=0. if ratio_ok.any() else "",
                                    variables_state=int(state_ok.sum()),variables_dynamic=int(dynamic_ok.sum()),
                                    variables_ratio=int(ratio_ok.sum()),ratio_undefined=int((dynamic_ok & ~ratio_ok).sum())))
                for j,var in enumerate(stats["features"]):
                    variables.append(dict(scope=scope,horizon=h,density=tier,variable=var,
                                          patients=contributions[tier+1,j],observations=int(n[j]),pairs=int(dn[j]),
                                          normalized_mae=mae[j] if n[j] else "",
                                          native_mae=mae[j]*stats["stds"][j] if n[j] else "",
                                          dynamic_mae=dmae[j] if dynamic_ok[j] else "",
                                          observed_change_variance=tv[j] if dn[j] else "",
                                          predicted_change_variance=0. if dn[j] else "",
                                          ratio=0. if ratio_ok[j] else "",
                                          ratio_status="defined" if ratio_ok[j] else
                                          ("zero observed variance" if dynamic_ok[j] else "insufficient support")))
            print(scope,h,flush=True)
    write_rows(out,"R2_development_results.csv",summary)
    write_rows(out,"R2_metric_diagnostics.csv",variables)
    write_rows(out,"R4_aggregation_validation.csv",flows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.private_root.resolve(),args.output.resolve())
