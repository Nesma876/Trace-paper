"""Common development-only trajectory, cohort and clinical reporting."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from simulation_support import density_tier, validation_data, write_rows
from simulation_estimator import STREAMS
from trace.models.neural_v3 import _split_latent
from trace.physionet2019 import internal
from trace.physionet2019.pipeline import sha
from trace.physionet2019.schema import HEADER
from validate_frozen_rssm import verified_data_root

HORIZONS = (1,4,12,24,48)
BUDGETS = (20,50,100,200)
COVERAGES = (.5,.8,.9,.95)


def load_models(root, seed=17):
    manifest = json.loads((root/"outputs/v4_internal/frozen_seed_checkpoint_manifest.json").read_text())
    for name in internal.config()["models"]:
        record, = [r for r in manifest if r["seed"] == seed and r["model"] == name]
        path = root/"checkpoints/v4_internal"/record["checkpoint"]
        if sha(internal.CONFIG_PATH) != record["config_hash"] or sha(path) != record["checkpoint_hash"]:
            raise ValueError("Checkpoint provenance mismatch")
        model = internal.make_model(name)
        if name == "linear_ar":
            with np.load(path, allow_pickle=False) as archive:
                model.weights, model.variance = archive["weights"], archive["variance"]
        else:
            model.load_state_dict(torch.load(path, weights_only=True))
            model.eval()
        yield name, model


def persistence(x, horizon):
    """Last training-normalized carried value. Elapsed −1 denotes training-mean fallback."""
    dim = x.shape[-1]//3
    last = x[:, -1]
    values = torch.where(last[:, 2*dim:] >= 0, last[:, :dim], 0)
    return values[:, None].expand(-1,horizon,-1)


def gaussian(model, x):
    if hasattr(model,"predict"):
        return tuple(torch.as_tensor(a.copy()) for a in model.predict(x[:, -1].numpy()))
    return internal.prior(model,x)


@torch.no_grad()
def trajectories(name, model, context, horizon, *, draws=None, generator=None):
    if draws is None:
        x = context
    else:
        x = context.repeat(draws,1,1)
    result = []
    for _ in range(horizon):
        if draws is not None and name == "rssm":
            # Each particle samples its own prior path over the current window.
            h = x.new_zeros(len(x),model.deterministic_dim)
            z = x.new_zeros(len(x),model.latent_dim)
            for row in x.unbind(1):
                h = model.rnn(torch.cat((row,z),-1),h)
                pm, pl = _split_latent(model.prior(h))
                z = pm + (.5*pl).exp()*torch.randn(pm.shape,generator=generator)
            mu, lv = model.decoder(torch.cat((h,z),-1)).chunk(2,-1)
            lv = lv.clamp(-6,3)
        else:
            mu, lv = gaussian(model,x)
        y = mu if draws is None else mu + (.5*lv).exp()*torch.randn(mu.shape,generator=generator,dtype=mu.dtype)
        result.append(y)
        row = internal.generated_row(y,x[:, -1])
        x = torch.cat((x[:, 1:],row[:, None]),1)
    answer = torch.stack(result,1)
    return answer if draws is None else answer.reshape(draws,len(context),horizon,-1)


def points(pred, y, mask):
    """All inputs share origin × hourly step × variable and one observed mask."""
    delta = pred.diff(dim=-2)
    truth_delta = y.diff(dim=-2)
    adjacent = mask[:,1:] & mask[:,:-1]
    pred_adjacent, truth_adjacent = delta[...,adjacent], truth_delta[adjacent]
    truth_variance = truth_adjacent.var(unbiased=False).item() if adjacent.any() else math.nan
    return dict(state_mae=(pred-y).abs()[...,mask].mean().item(),
                dynamic_mae=(pred_adjacent-truth_adjacent).abs().mean().item(),
                variance_ratio=(pred_adjacent.var(dim=-1,unbiased=False).mean().item()/truth_variance
                                if truth_variance>0 else math.nan),
                lag1_correlation=lag_correlation(pred,mask))


def lag_correlation(pred,mask):
    """Centered pooled lag-1 correlation per variable, macro-averaged."""
    adjacent = mask[:,1:] & mask[:,:-1]
    pairs = []
    for j in range(pred.shape[-1]):
        use = adjacent[...,j]
        if use.sum() < 2:
            continue
        a, b = pred[...,1:,j][...,use], pred[...,:-1,j][...,use]
        a, b = a-a.mean(-1,keepdim=True), b-b.mean(-1,keepdim=True)
        denom = (a.square().sum(-1)*b.square().sum(-1)).sqrt()
        if (denom>0).any():
            pairs.append(((a*b).sum(-1)[denom>0]/denom[denom>0]).mean())
    return float(torch.stack(pairs).mean()) if pairs else math.nan


def empirical_scores(draws, target, mask):
    if not mask.any():
        return dict.fromkeys(("crps","energy","lower95","upper95","coverage95","width95"),math.nan)
    obs = draws[:,mask].double()
    k = len(obs)
    ordered = obs.sort(dim=0).values
    rank = 2*torch.arange(k,dtype=torch.float64)-k+1
    crps = (obs-target[mask]).abs().mean(0)-(ordered*rank[:,None]).sum(0)/(k*k)
    energy = []
    for samples,y,m in zip(draws.transpose(0,1),target,mask):
        if m.any():
            a = samples[:,m].double()
            energy.append(((a-y[m]).norm(dim=1).mean()-torch.cdist(a,a).mean()/2)/m.sum().sqrt())
    quantiles = obs.quantile(torch.tensor([.025,.975],dtype=obs.dtype),dim=0)
    return dict(crps=float(crps.mean()),energy=float(torch.stack(energy).mean()),
                lower95=float(quantiles[0].mean()),upper95=float(quantiles[1].mean()),
                coverage95=float(((target[mask]>=quantiles[0]) & (target[mask]<=quantiles[1])).float().mean()),
                width95=float((quantiles[1]-quantiles[0]).mean()))


def stratified_calibration(model, full, patients, stats):
    x,y,m = full
    owners = np.repeat(np.arange(len(patients)),[max(0,len(p[0])-4) for p in patients])
    rng = np.random.default_rng(4317)
    fit = np.isin(owners,rng.permutation(len(patients))[:len(patients)//2])
    mu, lv = (torch.cat(chunks) for chunks in zip(*(gaussian(model,b) for b in x.split(1024))))
    y, m = y[:,-1].double(), m[:,-1]
    mu, lv = mu.double(), lv.double()
    residual = y-mu
    fit_mask = m & torch.as_tensor(fit)[:,None]
    sd = (.5*lv).exp()
    factor = float((residual[fit_mask]/sd[fit_mask]).square().mean().sqrt())
    tiers = density_tier(x[...,33:66].mean((1,2)).numpy())
    results = []
    for method, scale in (("native",1.),("posthoc_pooled_sigma",factor)):
        s = sd*scale
        z = residual/s
        cdf = torch.special.ndtr(z)
        crps = s*(z*(2*cdf-1)+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi))
        nll = (math.log(2*math.pi)+2*s.log()+z.square())/2
        for tier in (-1,0,1,2):
            selected = m & torch.as_tensor(~fit & ((tiers == tier) if tier >= 0 else True))[:,None]
            for j,var in enumerate(["all",*stats["features"]]):
                chosen = selected if j==0 else selected[:,j-1]
                if chosen.sum() < 8:
                    continue
                def cells(a):
                    return (a if j==0 else a[:,j-1])[chosen]
                row = dict(method=method, variable=var, density=tier, scale=scale,
                           fit_patients=len(patients)//2,evaluation_patients=len(patients)-len(patients)//2,
                           observations=int(chosen.sum()), nll=float(cells(nll).mean()),
                           crps=float(cells(crps).mean()),mae=float(cells(residual).abs().mean()),
                           bias=float(cells(residual).mean()), standardized_p05=float(cells(z).quantile(.05)),
                           standardized_p95=float(cells(z).quantile(.95)))
                for level in COVERAGES:
                    label = str(round(100*level))
                    q = torch.special.ndtri(torch.tensor((1+level)/2,dtype=torch.float64)).item()
                    row[f"coverage{label}"] = float((cells(z).abs()<=q).double().mean())
                    row[f"width{label}"] = 2*q*float(cells(s).mean())
                results.append(row)
    return results


def validation_panel(patients, size=128):
    rng = np.random.default_rng(4317)
    candidates = [(i,int(rng.integers(3,len(p[0])-4))) for i,p in enumerate(patients) if len(p[0])>=8]
    subset = rng.choice(len(candidates),size=min(size,len(candidates)),replace=False)
    chosen = [candidates[i] for i in sorted(subset)]
    context,target,mask = [],[],[]
    for i,t in chosen:
        x,y,m,_ = patients[i]
        context.append(x[t-3:t+1])
        target.append(y[t+1:t+5])
        mask.append(m[t+1:t+5])
    return tuple(torch.as_tensor(np.stack(a)) for a in (context,target,mask))


def cohort_and_persistence(patients, stats, demographics):
    p_rows, flow = [], []
    features = stats["features"]
    for scope in ("horizon_specific","fixed_48"):
        for h in HORIZONS:
            counts, errors, origins, eligible = [], [], [], []
            for x,y,m,_ in patients:
                required = 48 if scope=="fixed_48" else max(h,4)
                t = np.arange(3,max(3,len(x)-required))
                diff = np.abs(y[t+h]-x[t,:len(features)])
                mask = m[t+h]
                origins.append(len(t))
                eligible.append(len(t)>0)
                counts.append(mask.sum(0))
                errors.append((diff*mask).sum(0))
            counts,errors = np.stack(counts),np.stack(errors)
            contributing = counts.sum(1)>0
            n = counts.sum(0)
            deployed = n>=100
            patient_average = errors.sum(1)[contributing]/counts.sum(1)[contributing]
            flow.append(dict(scope=scope,horizon=h,patients=len(patients),eligible=sum(eligible),
                             contributing=int(contributing.sum()),short_context=sum(len(p[0])<4 for p in patients),
                             insufficient_followup=sum(len(p[0])>=4 and not e for p,e in zip(patients,eligible)),
                             eligible_no_observed_endpoint=sum(eligible)-int(contributing.sum()),origins=sum(origins),
                             observations=int(n.sum()),support_50=int((n>=50).sum()),
                             support_100=int(deployed.sum()),support_200=int((n>=200).sum())))
            p_rows.append(dict(scope=scope,horizon=h,patients=int(contributing.sum()),observations=int(n.sum()),
                               micro_mae=errors.sum()/n.sum(),macro_mae=(errors.sum(0)[deployed]/n[deployed]).mean(),
                               patient_balanced_micro_mae=patient_average.mean(),first_difference_variance=0.))
    # Characteristics for the distinct common-48h eligibility and contribution groups.
    eligible=np.array([len(p[0])>=52 for p in patients])
    contributing=np.array([p[2][51:].any() for p in patients])
    cohort=[]
    for label, data in demographics.items():
        a=np.asarray(data,dtype=float)
        for group, selected in (("eligible",eligible),("contributing",contributing)):
            g1,g0=a[selected & np.isfinite(a)],a[~selected & np.isfinite(a)]
            denom=np.sqrt((g1.var(ddof=1)+g0.var(ddof=1))/2)
            cohort.append(dict(group=group,characteristic=label,selected_n=len(g1),other_n=len(g0),
                               selected_mean=g1.mean(),other_mean=g0.mean(),
                               standardized_difference=(g1.mean()-g0.mean())/denom if denom>0 else ""))
    return p_rows,flow,cohort


def inverse(values, mean, scale):
    return values*scale+mean


def paired_units(prediction, baseline,y,mask,stats,name, horizons=None, owners=None):
    """Paired observation-weighted native-unit estimates with patient-cluster resampling."""
    rng=np.random.default_rng(4317)
    rows=[]
    horizons=range(1,y.shape[1]+1) if horizons is None else horizons
    owners=np.arange(len(y)) if owners is None else np.asarray(owners)
    for h, horizon in enumerate(horizons):
        for var in ("HR","MAP","Resp","O2Sat","Temp","Lactate","Creatinine"):
            j=stats["features"].index(var)
            keep=mask[:,h,j].numpy()
            count=int(keep.sum())
            _, cluster=np.unique(owners[keep],return_inverse=True)
            n_patients=len(np.unique(cluster))
            if n_patients < 2:
                continue
            mean=stats["means"][j]
            scale=stats["stds"][j]
            target=inverse(y[:,h,j].double().numpy()[keep],mean,scale)
            a=np.abs(inverse(prediction[:,h,j].double().numpy()[keep],mean,scale)-target)
            b=np.abs(inverse(baseline[:,h,j].double().numpy()[keep],mean,scale)-target)
            d=a-b
            counts=np.bincount(cluster)
            totals=np.bincount(cluster,weights=d)
            sampled=rng.integers(0,n_patients,size=(2000,n_patients))
            boot=totals[sampled].sum(1)/counts[sampled].sum(1)
            low,high=np.quantile(boot,[.025,.975])
            rows.append(dict(model=name,seed=17,horizon=horizon,variable=var,patients=n_patients,observations=count,
                             mae=a.mean(),persistence_mae=b.mean(),difference=d.mean(),ci_low=low,ci_high=high))
    return rows


@torch.no_grad()
def run(root,out):
    data,stats=verified_data_root(root)
    demographics={key:[] for key in ("Age","Gender","stay_hours","SepsisLabel","initial_HR","observation_density")}
    read=internal.read_psv
    def capture(path):
        a=read(path)
        demographics["Age"].append(a[0,HEADER.index("Age")])
        demographics["Gender"].append(a[0,HEADER.index("Gender")])
        demographics["stay_hours"].append(len(a))
        demographics["SepsisLabel"].append(a[:,HEADER.index("SepsisLabel")].max())
        demographics["initial_HR"].append(a[0,HEADER.index("HR")])
        return a
    with patch.object(internal,"read_psv",capture):
        patients,full=validation_data(root,data,stats)
    demographics["observation_density"]=[p[2].mean() for p in patients]
    models=list(load_models(root))
    rssm=dict(models)["rssm"]
    cal=stratified_calibration(rssm,full,patients,stats)
    write_rows(out,"R1ter_calibration_results.csv",cal)
    p_rows,flow,cohort=cohort_and_persistence(patients,stats,demographics)
    write_rows(out,"R2_development_results.csv",p_rows)
    write_rows(out,"R4_development_checks.csv",flow)
    write_rows(out,"R4_development_characteristics.csv",cohort)
    x,y,mask=validation_panel(patients)
    base=persistence(x,y.shape[1])
    rows=[dict(model="persistence",mode="point",draws=0,stream="",metric=k,value=v)
          for k,v in points(base,y,mask).items()]
    for name,model in models:
        det=trajectories(name,model,x,4)
        for key,val in points(det,y,mask).items():
            rows.append(dict(model=name,mode="recursive_mean",draws=0,stream="",metric=key,value=val))
        for stream in STREAMS:
            samples=trajectories(name,model,x,4,draws=200,generator=torch.Generator().manual_seed(stream))
            if not torch.isfinite(samples).all():
                raise FloatingPointError(f"Non-finite paths for {name}")
            for budget in BUDGETS:
                s=samples[:budget]
                for mode, outputs in (("mc_mean",points(s.mean(0),y,mask)),
                                      ("individual_paths",points(s,y,mask)),
                                      ("probabilistic",empirical_scores(s,y,mask))):
                    for key,val in outputs.items():
                        rows.append(dict(model=name,mode=mode,draws=budget,stream=stream,metric=key,value=val))
        print(f"{name}: completed all streams",flush=True)
    write_rows(out,"R3_development_results.csv",rows)
    summary=[]
    for name in dict(models):
        keys={(r["mode"],r["metric"]) for r in rows if r["model"]==name and r["draws"]>0}
        for mode,key in sorted(keys):
            previous=None
            for budget in BUDGETS:
                vals=np.array([r["value"] for r in rows if (r["model"],r["mode"],r["metric"],r["draws"])==(name,mode,key,budget)])
                av,se=vals.mean(),vals.std(ddof=1)/2
                change=abs(av-previous) if previous is not None else ""
                threshold=.05 if key=="variance_ratio" else .02
                summary.append(dict(model=name,mode=mode,metric=key,draws=budget,mean=av,mc_se=se,
                                    change=change,threshold=threshold,passed="" if budget!=200 else bool(se<=threshold and change<=threshold),
                                    patients=len(x),observations=int(mask.sum())))
                previous=av
    write_rows(out,"R1ter_sample_metric_convergence.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.private_root.resolve(),args.output.resolve())
