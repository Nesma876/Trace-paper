"""Common-48 clinical evaluation linked to the frozen archive and R10 fit manifest."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from clinical_manifest import sha
from clinical_statistics import HORIZONS, aggregate, matching_support, patient_statistics
from objective_alignment import DirectGRU, historical_gru, recursive_forecast
from protected_storage import protected_root
from benchmark_execution import HORIZONS as ARCHIVED_HORIZONS, load_one
from benchmark_replay import bound_paths
from strong_point_baselines import reference_forecast, select_damping

MODELS = ("linear_ar", "gru", "transformer", "rssm")
SEEDS = (17,23,31,43,59)
NEW_SEEDS = (17,23,31)
H = [ARCHIVED_HORIZONS.index(h) for h in HORIZONS]


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def frozen_models(root, digest):
    train = root / ("trace-r10-"+digest[:16])
    manifest = root/"r10-development.json"
    if sha(manifest) != digest:
        raise ValueError("Unexpected development manifest")
    budget=json.loads(manifest.read_text())["budget"]
    checkpoints = {}
    for variant in ("control1","recursive6","recursive12","direct48"):
        checkpoints[variant] = []
        for seed in NEW_SEEDS:
            path=train/f"{variant}-{seed}"/"resume.pt"
            record=torch.load(path, weights_only=True,map_location="cpu")
            if record["completed"] != budget["updates"] or record["contract"]["identity"] != digest or record["contract"]["seed"]!=seed or record["contract"]["variant"]!=variant:
                raise ValueError("Incomplete or mismatched clinical fit")
            checkpoints[variant].append((path,record["best"]))
    chosen=min(("recursive6","recursive12"),key=lambda v: np.mean([r["rollout_macro_mae"]["score"] for _,r in checkpoints[v]]))
    fits={}
    for label, variant, criterion in (("control1_nll","control1","one_step_nll"),
                                      ("control1_rollout","control1","rollout_macro_mae"),
                                      ("aligned_recursive",chosen,"rollout_macro_mae"),
                                      ("direct48","direct48","rollout_macro_mae")):
        fits[label]=[]
        for seed,(path,record) in zip(NEW_SEEDS,checkpoints[variant]):
            model=DirectGRU() if variant=="direct48" else historical_gru()
            item=record[criterion]
            model.load_state_dict(item["model"])
            fits[label].append((model.eval(),{"seed":seed,"variant":variant,"checkpoint_step":item["step"],
                                            "criterion_value":item["score"],"archive_sha256":sha(path)}))
    return fits


def lambda_on_validation(paths, stats):
    rng=np.random.default_rng(4317)
    def development():
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _,y,m,_ in pool.map(lambda p:load_one(p,stats),paths):
                if len(y)<52:
                    continue
                at=int(rng.integers(3,len(y)-48))
                yield y[:at+1],m[:at+1],y[at+48],m[at+48]
    return select_damping(development(),source="A",split="validation")


def archived_values(array, *, external_replay=False):
    hourly = array[H] if external_replay else array[1,H]
    return hourly[...,[1,0,3,2]].transpose(1,0,2,3)


def paired(g, reference, *, draws, minimum, seed_resample):
    """Fixed support; batched patient multinomial weights for paired contrasts."""
    rng = np.random.default_rng(4317)
    eligible=reference[...,1].sum(axis=0)>=minimum
    g=g[:,:,eligible,:]
    b=reference[:,eligible,:]
    patients=len(b)
    if not b.shape[1]:
        raise ValueError("No bootstrap support")
    result=[]
    size=g.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        for begin in range(0,draws,256):
            step=min(256,draws-begin)
            weights=rng.multinomial(patients,np.full(patients,1/patients),size=step).astype(float)
            base=(weights @ b.reshape(patients,-1)).reshape(step,-1,2)
            estimates=[]
            for sample in g:
                fitted=(weights @ sample.reshape(patients,-1)).reshape(step,-1,2)
                estimates.append((fitted[...,0]/fitted[...,1]).mean(1))
            learned=np.stack(estimates,axis=1)
            if seed_resample and size>1:
                learned=learned[np.arange(step)[:,None],rng.integers(size,size=(step,size))]
            result.extend(learned.mean(1)-(base[...,0]/base[...,1]).mean(1))
    return np.asarray(result)


def report(part, reference, methods):
    rows=[]
    for label,fits in methods.items():
        matching_support(fits,reference)
        for j,h in enumerate(HORIZONS):
            for metric, columns in (("state",slice(0,2)),("dynamic",slice(2,4))):
                b=reference[:,j,:,columns]
                g=fits[:,:,j,:,columns]
                if metric=="dynamic":
                    eligible_at_endpoint=reference[:,j,:,1].sum(axis=0)>=100
                    b=b.copy()
                    g=g.copy()
                    b[:,~eligible_at_endpoint]=0
                    g[:,:,~eligible_at_endpoint]=0
                a=aggregate(b)
                s=[aggregate(item) for item in g]
                primary=metric=="state" and h==48 and label in ("control1_rollout","aligned_recursive","direct48")
                draws=50000 if primary else 2000
                ci=paired(g,b,draws=draws,minimum=100,seed_resample=True)
                fixed=paired(g,b,draws=2000,minimum=100,seed_resample=False) if len(g)>1 else ci
                finite=ci[np.isfinite(ci)]
                fixed=fixed[np.isfinite(fixed)]
                alpha=.05/6 if primary else .05
                actual=float(np.mean([v["variable_macro"] for v in s]))
                extra={}
                if label in ("control1_nll","aligned_recursive","direct48"):
                    control=methods["control1_rollout"][:,:,j,:,columns].copy()
                    if metric=="dynamic":
                        control[:,:,~eligible_at_endpoint]=0
                    delta=g.copy()
                    delta[...,0]-=control[...,0]
                    zero=b.copy()
                    zero[...,0]=0
                    contrasts=paired(delta,zero,draws=2000,minimum=100,seed_resample=True)
                    contrasts=contrasts[np.isfinite(contrasts)]
                    extra={"vs_rollout_control":actual-float(np.mean([aggregate(c)["variable_macro"] for c in control])),
                           "vs_rollout_control_pointwise_interval":np.quantile(contrasts,[.025,.975]).tolist()
                           if len(contrasts) else None}
                if label not in ("persistence","rolling4","damped") and h==48:
                    for comparator in ("rolling4","damped"):
                        strong=methods[comparator][0,:,j,:,columns].copy()
                        if metric=="dynamic":
                            strong[:,~eligible_at_endpoint]=0
                        contrast=paired(g,strong,draws=2000,minimum=100,seed_resample=True)
                        contrast=contrast[np.isfinite(contrast)]
                        extra["vs_"+comparator]=actual-aggregate(strong)["variable_macro"]
                        extra["vs_"+comparator+"_pointwise_interval"] = (
                            np.quantile(contrast,[.025,.975]).tolist() if len(contrast) else None
                        )
                rows.append(dict(partition=part,model=label,horizon=h,metric=metric,
                                 macro=actual,persistence=a["variable_macro"],
                                 difference=actual-a["variable_macro"],
                                 relative_improvement=1-actual/a["variable_macro"] if a["variable_macro"] else None,
                                 patient_balanced=float(np.mean([v["patient_balanced"] for v in s])),
                                 persistence_patient_balanced=a["patient_balanced"],
                                 observation_weighted=float(np.mean([v["observation_weighted"] for v in s])),
                                 persistence_observation_weighted=a["observation_weighted"],
                                 interval=np.quantile(finite,[alpha/2,1-alpha/2]).tolist() if len(finite) else None,
                                 patient_only_interval=np.quantile(fixed,[.025,.975]).tolist() if len(fixed) else None,
                                 seed_macro=[v["variable_macro"] for v in s],
                                 finite_draws=len(finite), draws=draws, family_alpha=alpha,
                                 observed_count=int(b[...,1].sum()),
                                 supported_variables=a["supported_variables"].tolist(),
                                 per_variable_macro=np.mean([v["per_variable"] for v in s],axis=0).tolist(),
                                 **extra))
    return rows


@torch.no_grad()
def accumulate(paths, stats, historical, flow, rate, fits):
    n=len(paths)
    out={v: np.zeros_like(historical) for v in ("persistence","rolling4","damped")}
    learned={k:np.zeros((len(f),*historical.shape),dtype=np.float64) for k,f in fits.items()}
    active=np.flatnonzero(flow)
    leads=np.arange(1,49)
    batch=[]

    def consume():
        if not batch:
            return
        x,y,m,owners=map(np.concatenate,zip(*batch))
        ids, inverse=np.unique(owners,return_inverse=True)
        ctx=torch.from_numpy(x)
        for label,models in fits.items():
            for j,(model,_) in enumerate(models):
                p=(model(ctx) if label=="direct48" else recursive_forecast(model,ctx,48))[0].numpy()
                learned[label][j,ids]+=patient_statistics(p,y,m,inverse,len(ids))
        batch.clear()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(x,y,m,_) in zip(active,pool.map(lambda i:load_one(paths[i],stats),active)):
            t=np.arange(3,len(y)-48)
            if len(t)!=flow[i]:
                raise ValueError("Archived patient origin count differs")
            y_future=y[t[:,None]+leads]
            m_future=m[t[:,None]+leads]
            owners=np.zeros(len(t),dtype=int)
            for variant in out:
                predicted=np.stack([reference_forecast(y[:end+1],m[:end+1],leads,variant=variant,damping=rate) for end in t])
                out[variant][i]=patient_statistics(predicted,y_future,m_future,owners,1)[0]
            if fits:
                batch.append((x[t[:,None]+np.arange(-3,1)],y_future,m_future,np.full(len(t),i)))
                if sum(len(item[0]) for item in batch)>=256:
                    consume()
    consume()
    # The frozen persisted sufficient statistics bind order and observation support.
    matching_support(out["persistence"][None], historical)
    np.testing.assert_allclose(out["persistence"][...,::2],historical[...,::2],rtol=5e-6,atol=2e-6)
    out["persistence"]=historical
    return {**{k:v[None] for k,v in out.items()},**learned}


def run(source,root,mode,digest):
    torch.set_num_threads(4)
    start=time.monotonic()
    run,locations,stats=bound_paths(source)
    chosen_rate_path=root/"r11-damping-freeze.json"
    if chosen_rate_path.exists():
        rate=json.loads(chosen_rate_path.read_text())["rate"]
    else:
        rate=lambda_on_validation(locations["development"],stats)
        save_json(chosen_rate_path,{"rate":rate,"development":"Set A validation, one common-48 origin per eligible patient",
                                    "implementation_sha256":sha(HERE/"strong_point_baselines.py")})
    fits=frozen_models(root,digest) if mode=="r10" else {}
    support=json.loads((source/"statistics/internal/common_variable_eligibility.json").read_text())["eligible"]
    support=np.array(support,dtype=bool)
    receipt=root/f"{mode}-common48-evaluation-contract-v3.json"
    state={"damping_sha256":sha(chosen_rate_path),"archive_execution_sha256":sha(run/"execution.json"),
           "historical_support":support.tolist(),"program_sha256":sha(Path(__file__)),
           "development_manifest_sha256":digest if mode=="r10" else None,
           "selected_fits":{k:[m for _,m in f] for k,f in fits.items()},
           "primary_family":"R10 three variants by two systems, Bonferroni" if mode=="r10" else "R11 exploratory pointwise"}
    if receipt.exists():
        if json.loads(receipt.read_text())!=state:
            raise ValueError("Frozen evaluation contract changed")
    else:
        save_json(receipt,state)
    for part in ("internal","external"):
        final=root/f"{mode}-common48-{part}-aggregates-v3.json"
        if final.exists():
            continue
        with np.load(run/part/"persistence.npz",allow_pickle=False) as archive:
            flow=archive["flows"][1,ARCHIVED_HORIZONS.index(48)]
            baseline=archived_values(archive["statistics"])
        out=accumulate(locations[part], stats, baseline, flow, rate, fits)
        for label in MODELS:
            replay=part=="external" and mode=="r10"
            folder=run/"external_fixed_replay" if replay else run/part
            files=[folder/f"{label}_{seed}.npy" for seed in SEEDS]
            if all(p.is_file() for p in files):
                out["historical_"+label]=np.stack([
                    archived_values(np.load(p,mmap_mode="r"),external_replay=replay) for p in files
                ])
        # Drop ineligible patients, preserving their archived sorted order.
        use=flow>0
        reference=baseline[use][:,:,support]
        subset={k:v[:,use][:,:,:,support] for k,v in out.items()}
        rows=report(part,reference,subset)
        save_json(final,{"contract_sha256":sha(receipt),"patients":int(use.sum()),"origins":int(flow.sum()),
                         "rows":rows,"elapsed_seconds":time.monotonic()-start})
        print(mode,part,"finished",int(use.sum()),"eligible patients",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--authorized",action="store_true")
    parser.add_argument("--allowed-sid",action="append",default=[])
    parser.add_argument("--mode",choices=("r10","r11"),required=True)
    parser.add_argument("--manifest-sha")
    a=parser.parse_args()
    if a.mode=="r10" and not a.manifest_sha:
        parser.error("R10 requires the frozen development manifest digest")
    root=protected_root(a.root,authorized=a.authorized,allowed_sids=a.allowed_sid,minimum_free_bytes=15*1024**3)
    run(a.source.resolve(),root,a.mode,a.manifest_sha)
