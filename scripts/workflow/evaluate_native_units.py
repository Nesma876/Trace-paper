import json
import numpy as np
from audit_inputs import configured_path,root,protected,write
from evaluate_multiscale import MODELS,HORIZONS,METRICS
from build_supplement import make_table

UNITS=dict(zip(
    "HR O2Sat Temp SBP MAP DBP Resp BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos Calcium Chloride Creatinine Bilirubin_direct Glucose Lactate Magnesium Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT WBC Fibrinogen Platelets".split(),
    ("beats/min","%","deg C","mm Hg","mm Hg","mm Hg","breaths/min","mmol/L","mmol/L","%","unitless","mm Hg","%","IU/L","mg/dL","IU/L","mg/dL","mmol/L","mg/dL","mg/dL","mg/dL","mg/dL","mmol/dL","mg/dL","mmol/L","mg/dL","ng/mL","%","g/dL","s","thousands/uL","mg/dL","thousands/uL"),strict=True))

def run():
    stats=json.loads((protected/"r10-preprocessing.json").read_text())
    features=stats["features"]
    hist=np.asarray(json.loads((protected/"r10-common48-evaluation-contract-v3.json").read_text())["historical_support"],bool)
    rows=[["system","horizon","metric","variable","unit","configuration","patients","observations","mae","difference_vs_persistence"]]
    highlights=[]
    names=("HR","MAP","SBP","O2Sat","Lactate","Potassium","Creatinine","Platelets")
    for p,label in (("internal","A"),("external","B")):
        with np.load(configured_path("TRACE_CACHE_DIR")/f"protected-final-sufficient-{p}.npz",allow_pickle=False) as f:
            a=f["aggregates"]
        for j,h in enumerate(HORIZONS):
            for k,metric in enumerate(METRICS):
                n=a[0,0,:,j,k,:,0]
                keep=hist&(n.sum(0)>=100)
                if isinstance(metric,int): keep &= a[0,0,:,j,0,:,0].sum(0)>=100
                for v in np.flatnonzero(keep):
                    count=int(n[:,v].sum()); patient=int((n[:,v]>0).sum()); sd=stats["stds"][v]
                    scores=a[:,:,:,j,k,v,1].sum(2).mean(1)/count*sd
                    name=features[v]
                    for conf,score in zip(MODELS,scores):
                        rows.append([p,h,metric,name,UNITS[name],conf,patient,count,score,score-scores[0]])
                    if h==48 and metric=="endpoint" and name in names:
                        highlights.append([label,name,UNITS[name],patient,count,f"{scores[-1]:.3f}",f"{scores[0]:.3f}",f"{scores[-1]-scores[0]:+.3f}"])
    write("TRACE_ORIGINAL_UNIT_RESULTS.csv",rows)
    make_table("final_native",["Set","Variable","Raw unit","Patients","Cells","Direct","Point","Difference"],
               highlights,"Illustrative native-unit 48-hour endpoint errors for the requested variables. Rows require sufficient matched support. Each difference is descriptive.")
if __name__=="__main__":run()
