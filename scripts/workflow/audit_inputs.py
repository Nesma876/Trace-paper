import csv,json,sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from evaluate_common48 import bound_paths
from trace.physionet2019.data import read_psv
from trace.physionet2019.schema import HEADER
from trace.physionet2019.policy import model_values

import os

def configured_path(variable):
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"Set {variable} to the required authorized local path.")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{variable} directory is absent: {path}")
    return path

class InputPath:
    def __init__(self, variable):
        self.variable = variable

    def __truediv__(self, name):
        return configured_path(self.variable) / name

    @property
    def parent(self):
        return configured_path(self.variable).parent

root=InputPath("TRACE_OUTPUT_DIR")
here=InputPath("TRACE_REPLAY_ROOT")
a=InputPath("TRACE_BENCHMARK_DIR")
protected=InputPath("TRACE_RECEIPTS_DIR")
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f); w.writerows(rows)

def aggregate():
    stats=json.loads((protected/"r10-preprocessing.json").read_text())
    sd=dict(zip(stats["features"],stats["stds"],strict=True))
    scores=read(a/"R10_COMMON48_SCORES.csv")
    v=defaultdict(dict)
    for r in read(a/"R10_COMMON48_VARIABLES.csv"):
        v[r["partition"],r["model"],r["horizon"],r["metric"]][r["variable"]]=float(r["macro"])
    score={(r["partition"],r["model"],r["horizon"],r["metric"]):r for r in scores}
    contrasts={(r["partition"],r["model"],r["horizon"],r["metric"],r["comparator"]):r for r in read(a/"R10_COMMON48_CONTRASTS.csv")}
    cols=["system","metric","comparator","variable","full_effect"]
    drops=[cols+["without_variable_effect"]]
    contrib=[cols+["equal_variable_contribution","weight"]]
    weights=[["system","metric","estimand","direct","point","difference","ci_low","ci_high","alpha","status"]]
    orig=[["system","configuration","hours","metric","variable","native_mae","native_difference_vs_point","frozen_set_a_sd"]]
    interaction=[["metric","common_variables","set_a","set_b","set_b_minus_a","status"]]
    for (p,m,h,k),values in v.items():
        ref=v[p,"persistence",h,k]
        for name,value in values.items():
            orig.append([p,m,h,k,name,value*sd[name],(value-ref[name])*sd[name],sd[name]])
    for p in ("internal","external"):
        for k in ("state","dynamic"):
            d=v[p,"direct48","48",k]
            for model in ("persistence","rolling4","damped","aligned_recursive"):
                b=v[p,model,"48",k]
                assert d.keys()==b.keys()
                effects={name:d[name]-b[name] for name in d}
                n=len(effects); full=sum(effects.values())/n
                np.testing.assert_allclose(full,float(contrasts[p,"direct48","48",k,model]["difference"]),atol=1e-12)
                for name,x in effects.items():
                    drops.append([p,k,model,name,full,(full*n-x)/(n-1)])
                    contrib.append([p,k,model,name,full,x/n,1/n])
            base=score[p,"persistence","48",k]; f=score[p,"direct48","48",k]
            c=contrasts[p,"direct48","48",k,"persistence"]
            for field in ("macro","patient_balanced","observation_weighted"):
                x,y=float(f[field]),float(base[field])
                ci=[c[z] for z in ("ci_low","ci_high","alpha")] if field=="macro" else ["","",""]
                weights.append([p,k,field,x,y,x-y,*ci,("existing interval" if field=="macro" else "descriptive only")])
    for k in ("state","dynamic"):
        a1,b1=[v[p,"direct48","48",k] for p in ("internal","external")]
        keys=sorted(a1.keys()&b1.keys())
        val=[np.mean([v[p,"direct48","48",k][x]-v[p,"persistence","48",k][x] for x in keys]) for p in ("internal","external")]
        interaction.append([k,len(keys),*val,val[1]-val[0],"descriptive"])
    for name,data in (("TRACE_LEAVE_ONE_VARIABLE_OUT.csv",drops),("TRACE_WEIGHTING_CONTRIBUTIONS.csv",contrib),("TRACE_WEIGHTING_PAIRED_INFERENCE.csv",weights),("TRACE_ORIGINAL_UNIT_RESULTS.csv",orig),("TRACE_COMMON_VARIABLE_SYSTEM_CONTRAST.csv",interaction)):
        write(name,data)
    factor=json.loads((a.parent/"gaussian_joint_factors.json").read_text())
    print("Gaussian keys",list(factor),flush=True)
    time=np.asarray(factor["temporal_cholesky"]); variable=np.asarray(factor["variable_cholesky"])
    arrays=(time@time.T,variable@variable.T)
    for matrix in arrays:
        np.testing.assert_allclose(matrix,matrix.T,atol=1e-12)
        np.testing.assert_allclose(matrix.diagonal(),1.,atol=1e-10)
        assert np.linalg.eigvalsh(matrix).min()>0
    scales=np.array([float(r["scaled_sd"]) for r in read(a.parent/"gaussian_persistence_parameters.csv")]).reshape(48,33)
    moment=np.array([float(r["moment_sd"]) for r in read(a.parent/"gaussian_persistence_parameters.csv")]).reshape(48,33)
    np.testing.assert_allclose(scales,moment,rtol=0,atol=0)
    w=scales/scales.size
    var_ind=(w*w).sum()
    var_corr=(w*(arrays[0]@w@arrays[1].T)).sum()
    write("TRACE_GAUSSIAN_ANALYTIC_CHECK.csv",[["temporal_min_eigenvalue","variable_min_eigenvalue","all_cell_mean_independent_variance","all_cell_mean_correlated_variance"],[*(np.linalg.eigvalsh(x).min() for x in arrays),var_ind,var_corr]])
    print("Aggregate contrasts, leave-one-out and Gaussian factor check complete",flush=True)

def raw_audit():
    _,parts,stats=bound_paths(configured_path("TRACE_REPLAY_ROOT"))
    features=stats["features"]
    indices=[HEADER.index(x) for x in features]
    means=np.asarray(stats["means"]); sd=np.asarray(stats["stds"])
    head=["system","variable","scale","finite_cells","patients","total_rows","mean","sd","min","p01","median","p99","max","frozen_a_mean","frozen_a_sd","abs_z_gt_5","adjacent_pairs_common48","adjacent_patients","adjacent_origins","adjacent_mae","top_patient_error_share","top_five_patient_error_share","median_latest_age","never_observed_origins"]
    rows=[head]
    for p in ("internal","external"):
        raw_values=[[] for _ in features]; clean_values=[[] for _ in features]
        pair_count=np.zeros(33,int); origin_count=pair_count.copy(); age_values=[[] for _ in features]
        never=pair_count.copy(); error=[]; counts=[]; patients=np.zeros((2,33),int); total=0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for raw in pool.map(read_psv,parts[p]):
                clean=model_values(raw,stats); rr=raw[:,indices]; total+=len(raw)
                fs=np.isfinite(clean); rs=np.isfinite(rr); patients+=np.array([rs.any(0),fs.any(0)])
                for j in range(len(features)):
                    raw_values[j].extend(rr[rs[:,j],j]); clean_values[j].extend(clean[fs[:,j],j])
                if len(raw)<52: continue
                origins=np.arange(3,len(raw)-48)
                idx=origins[:,None]+np.arange(1,49)
                m=fs[idx]; adj=m[:,1:] & m[:,:-1]
                sq=np.where(adj,abs(np.diff(clean[idx],axis=1))/sd,0)
                c=adj.sum((0,1)); pair_count+=c
                origin_count+=(adj.any(1)).sum(0)
                counts.append(c); error.append(sq.sum((0,1)))
                seen=np.maximum.accumulate(np.where(fs,np.arange(len(raw))[:,None],-1),axis=0)[origins]
                age=origins[:,None]-seen
                never+=(seen<0).sum(0)
                for j in range(len(features)): age_values[j].extend(age[seen[:,j]>=0,j])
        c=np.asarray(counts); e=np.asarray(error); totals=e.sum(0)
        for j,name in enumerate(features):
            for i,(label,vals) in enumerate((("raw",raw_values[j]),("filtered",clean_values[j]),("standardized",(np.asarray(clean_values[j])-means[j])/sd[j]))):
                vals=np.asarray(vals)
                numeric=[vals.mean(),vals.std(),*np.quantile(vals,[0,.01,.5,.99,1])] if len(vals) else [""]*7
                extras=([int((abs(vals)>5).sum())] if label=="standardized" else [""])
                extras+=([pair_count[j],int((c[:,j]>0).sum()),origin_count[j],totals[j]/pair_count[j] if pair_count[j] else "",
                          e[:,j].max()/totals[j] if totals[j] else "",sum(np.sort(e[:,j])[-5:])/totals[j] if totals[j] else "",
                          np.median(age_values[j]) if age_values[j] else "",never[j]] if label=="standardized" else [""]*8)
                rows.append([p,name,label,len(vals),patients[min(i,1),j],total,*numeric,means[j],sd[j],*extras])
        print("Raw quality complete",p,flush=True)
    write("TRACE_VARIABLE_SHIFT_AUDIT.csv",rows)
if __name__=="__main__":
    {"aggregate":aggregate,"raw":raw_audit}[sys.argv[1]]()
