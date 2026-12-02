"""Development-only common-support and long-horizon native-unit checks."""
import argparse
from pathlib import Path

import numpy as np
import torch

from simulation_support import density_tier, validation_data, write_rows
from stochastic_rollout import HORIZONS, load_models, paired_units, persistence, trajectories
from validate_frozen_rssm import verified_data_root


def common_support(patients, horizons=(4,12,24,48), minimum=100):
    result=[]
    for h in horizons:
        result.append(np.stack([p[2][3+h:len(p[2])-48+h].sum(0)
                                if len(p[2])>=52 else np.zeros(p[2].shape[1],dtype=int)
                                for p in patients]))
    counts=np.stack(result)
    return (counts.sum(1)>=minimum).all(0),counts


def select_examples(contexts, owner, seed=4317):
    """Target-free example selection after eligible origin filtering."""
    rng=np.random.default_rng(seed)
    owner=np.asarray(owner)
    groups={p:np.flatnonzero(owner==p) for p in np.unique(owner)}
    one=np.array([rng.choice(indices) for indices in groups.values()])
    x=contexts[one]
    observed=x[...,33:66].astype(bool)
    density=density_tier(observed.mean((1,2)))
    pairs=observed[:,1:] & observed[:,:-1]
    delta=np.abs(np.diff(x[...,:33],axis=1))
    variability=density_tier([np.median(v[m]) if m.any() else 0 for v,m in zip(delta,pairs)])
    result={}
    unused=np.ones(len(one),dtype=bool)
    for label, mask in [("random",np.ones(len(one),dtype=bool)),
                        *[(f"density_{i}",density==i) for i in range(3)],
                        *[(f"variability_{i}",variability==i) for i in range(3)]]:
        pool=np.flatnonzero(mask & unused)
        if len(pool):
            chosen=rng.choice(pool)
            unused[chosen]=False
            result[label]=int(one[chosen])
    return result


def long_panel(patients):
    rng=np.random.default_rng(4317)
    candidates=[(i,int(rng.integers(3,len(p[0])-48))) for i,p in enumerate(patients) if len(p[0])>=52]
    subset=np.sort(rng.choice(len(candidates),size=min(len(candidates),128),replace=False))
    x,y,m=[],[],[]
    for j in subset:
        i,t=candidates[j]
        context,target,active,_=patients[i]
        x.append(context[t-3:t+1])
        y.append(target[t+1:t+49])
        m.append(active[t+1:t+49])
    return tuple(torch.as_tensor(np.stack(a)) for a in (x,y,m))


@torch.no_grad()
def run(root,out):
    data,stats=verified_data_root(root)
    patients,_=validation_data(root,data,stats)
    rows=[]
    eligible=sum(len(p[0])>=52 for p in patients)
    for minimum in (50,100,200):
        support, counts=common_support(patients,minimum=minimum)
        for h,n in zip((4,12,24,48),counts):
            contributing=int((n[:,support].sum(1)>0).sum())
            rows.append(dict(minimum=minimum,horizon=h,eligible=eligible,contributing=contributing,
                             eligible_without_supported_endpoint=eligible-contributing,
                             support=int(support.sum()),observations=int(n[:,support].sum())))
    write_rows(out,"R4_fixed_support_sensitivity.csv",rows)
    x,y,mask=long_panel(patients)
    picked=[h-1 for h in HORIZONS]
    p=persistence(x,48)
    examples=select_examples(x.numpy(),np.arange(len(x)))
    assert len(set(examples.values()))==len(examples)
    reports=[]
    for name,model in load_models(root):
        prediction=trajectories(name,model,x,48)
        reports.extend(paired_units(prediction[:,picked],p[:,picked],y[:,picked],mask[:,picked],stats,name,HORIZONS))
    write_rows(out,"R5_development_common48_units.csv",reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(),args.output.resolve())
