"""Render existing aggregate results. No forecast inference or estimation."""
from pathlib import Path
import argparse
import subprocess
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent

PARTS=("internal","external")
MODELS=("persistence","rolling4","damped","aligned_recursive","direct48")
LABEL=("Point persistence","Rolling mean","Damped persistence","Recursive GRU","Direct GRU")
COLOR=("#555555","#007d62","#8e559b","#11698e","#b64b1c")
MARK=("o","v","D","s","^")
H=[12,24,48]
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))
def num(r,k):
    return float(r[k].replace(",","."))
def lookup(rows,*keys):
    out={tuple(r[k] for k in keys):r for r in rows}
    assert len(out)==len(rows)
    return out
def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)
def panel(ax,part,x=H):
    ax.set_xticks(x)
    ax.set_title(("Set A" if part=="internal" else "Set B"),loc="left",weight="bold")
    ax.grid(axis="y",alpha=.17)
def line(ax,x,values,j,label=None):
    ax.plot(x,values,marker=MARK[j],color=COLOR[j],label=label or LABEL[j],lw=1.25,ms=4)
def interval(ax,x,r,color,marker):
    d,lo,hi=[num(r,k) for k in ("difference","ci_low","ci_high")]
    assert lo<=d<=hi
    ax.errorbar(x,d,yerr=[[d-lo],[hi-d]],color=color,fmt=marker,capsize=2,ms=4,lw=1)
def fig_legend(fig,ax,n=3):
    handles,labels=ax.get_legend_handles_labels()
    if handles: fig.legend(handles,labels,ncol=n,loc="lower center",frameon=False)
    fig.tight_layout(rect=(0,.10,1,1))
def rows_a(name):return read(AUDIT/name)
def rows_p(name):return read(AGG/name)

def render(aggregates, benchmark, figure_output):
    global AGG, AUDIT, OUT
    AGG, AUDIT, OUT = aggregates, benchmark, figure_output
    from render_protocol import render_protocol
    render_protocol(OUT / "deepened_1.pdf")
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    sr=rows_a("R10_COMMON48_SCORES.csv")
    pr=rows_p("TRACE_PREFIX_LEVEL_RESULTS.csv")
    mr=rows_p("TRACE_MULTISCALE_DYNAMIC_RESULTS.csv")
    direct_rec=rows_p("TRACE_DIRECT_RECURSIVE_TEMPORAL.csv")
    scores=lookup(sr,"partition","model","horizon","metric")
    prefix=lookup(pr,"system","configuration","horizon","estimand")
    lag=lookup(mr,"system","configuration","horizon","lag")
    cmp=lookup(rows_a("R10_COMMON48_CONTRASTS.csv"),"partition","model","horizon","metric","comparator")
    dr=lookup(direct_rec,"system","horizon","metric")
    fig,ax=plt.subplots(3,2,figsize=(8,6.6),sharex=True)
    for col,p in enumerate(PARTS):
        for i,k in enumerate(("state","prefix","dynamic")):
            a=ax[i,col]; panel(a,p)
            for j,m in enumerate(MODELS):
                y=[num(prefix[p,m,str(h),"macro"],"score") if k=="prefix" else
                   num(scores[p,m,str(h),k],"macro") for h in H]
                line(a,H,y,j)
            if col==0:a.set_ylabel(("Endpoint MacroMAE","Prefix MacroMAE","DynamicMAE (1 h)")[i])
            if i==2:a.set_xlabel("Forecast horizon (h)")
    fig_legend(fig,ax[0,0]);save(fig,"audit_horizon_scores")
    fig,ax=plt.subplots(2,2,figsize=(8,4.3),sharex=True)
    for col,p in enumerate(PARTS):
        for i,k in enumerate(("state","dynamic")):
            a=ax[i,col];panel(a,p);a.axhline(0,color="#777",lw=.8)
            for j,m in enumerate(MODELS[3:],3):
                a.plot([],[],MARK[j],color=COLOR[j],label=LABEL[j])
                for h in H:interval(a,h+(-.45 if j==3 else .45),cmp[p,m,str(h),k,"persistence"],COLOR[j],MARK[j])
            if col==0:a.set_ylabel(("Endpoint difference","Adjacent-change difference")[i])
            if i==1:a.set_xlabel("Forecast horizon (h)")
    fig_legend(fig,ax[0,0],2);save(fig,"audit_horizon_contrasts")
    fig,ax=plt.subplots(1,2,figsize=(8,3.15),sharey=True)
    for j,k in enumerate(("state","dynamic")):
        a=ax[j]
        a.set_title(("Endpoint MacroMAE","DynamicMAE (1 h)")[j],weight="bold")
        a.axvline(0,color="#777",lw=.8)
        a.grid(axis="x",alpha=.17)
        for i,p in enumerate(PARTS):
            system=("A","B")[i]
            col=("#386880","#8a5717")[i]
            for h in H:
                row=cmp[p,"direct48",str(h),k,"aligned_recursive"]
                d,lo,hi=[num(row,key) for key in ("difference","ci_low","ci_high")]
                assert num(row,"alpha")==(.0125 if h==48 else .05)
                a.errorbar(d,H.index(h)+(i-.5)*.24,xerr=[[d-lo],[hi-d]],
                           fmt=("o","s")[i],color=col,mfc=col if h==48 else "white",
                           capsize=3,ms=5,label=f"Set {system}" if h==12 else None)
        a.set_yticks(range(3),[f"{h} h" for h in H])
        a.set_xlabel("Direct − recursive (standardized error)")
        a.set_xlim((-.133,.01) if j==0 else (-.008,.055))
    ax[0].invert_yaxis()
    fig_legend(fig,ax[0],2);save(fig,"audit_dissociation")
    fig,ax=plt.subplots(3,2,figsize=(8,5.35),height_ratios=[1,1,.48],sharey="row")
    lags=[1,4,8,12]
    for j,p in enumerate(PARTS):
        for i in range(2):panel(ax[i,j],p,lags)
        for m in (MODELS[0],MODELS[3],MODELS[4]):
            line(ax[0,j],lags,[num(lag[p,m,"48",str(d)],"score") for d in lags],MODELS.index(m))
        ax[1,j].axhline(0,color="#777",lw=.8)
        support=[lag[p,"direct48","48",str(d)] for d in lags]
        for d in lags:
            interval(ax[1,j],d,dr[p,"48",str(d)],COLOR[4],"^")
        ax[1,j].set_xlabel("Lag within 48-hour forecast (h)")
        a=ax[2,j]
        a.axis("off")
        table_artist=a.table(cellText=[[f"{int(row['pairs']):,}" for row in support],
                                       [row["variables"] for row in support]],
                             rowLabels=["Pairs","Variables"],colLabels=[f"{d} h" for d in lags],
                             cellLoc="center",bbox=[.19,0,.81,.95])
        table_artist.auto_set_font_size(False)
        table_artist.set_fontsize(8)
        for (row,col),cell in table_artist.get_celld().items():
            cell.set_linewidth(.25)
            if row==0:cell.set_facecolor("#edf1f4")
    ax[0,0].set_ylabel("Increment MAE");ax[1,0].set_ylabel("Direct − recursive")
    fig_legend(fig,ax[0,0]);save(fig,"audit_lags")
    fig,ax=plt.subplots(1,2,figsize=(8,3.2))
    w=lookup(rows_p("TRACE_WEIGHTING_PAIRED_INFERENCE.csv"),"system","estimand")
    for j,p in enumerate(PARTS):
        a=ax[j];panel(a,p);a.axhline(0,color="#777",lw=.8)
        for k,key in enumerate(("macro","patient_balanced","observation_weighted")):
            y=[num(scores[p,"direct48",str(h),"state"],key)-num(scores[p,"persistence",str(h),"state"],key) for h in H]
            a.plot(H,y,marker=("o","s","^")[k],color=("#202020","#11698e","#b64b1c")[k],label=("Variable macro","Patient-balanced","Observation-weighted")[k])
            r=w[p,key]; v=num(r,"difference")
            assert abs(v-y[-1])<1e-7
            a.errorbar(48+(k-1)*.7,v,yerr=[[v-num(r,"adjusted_low")],[num(r,"adjusted_high")-v]],fmt="none",color=("#202020","#11698e","#b64b1c")[k],capsize=3)
        a.set_xlabel("Forecast horizon (h)")
    ax[0].set_ylabel("Endpoint: direct − persistence")
    fig_legend(fig,ax[0]);save(fig,"audit_estimands")
    rr=rows_p("TRACE_PROBABILISTIC_INFERENCE.csv")
    hist=lookup(rows_a("R13_HISTORICAL_GRU_EXPANDED.csv"),"partition","horizon")
    ref=lookup(rows_a("R13_EXPANDED_REFERENCE_SCORES.csv"),"partition","horizon","reference")
    hs=[4,12,24,48]
    fig,ax=plt.subplots(4,2,figsize=(8,7.3),sharex=True)
    for j,p in enumerate(PARTS):
        for i,k in enumerate(("CRPS","coverage95","width95","energy")):
            a=ax[i,j];panel(a,p,hs)
            if i==3:
                line(a,hs,[num(hist[p,str(h)],"energy") for h in hs],3,"Benchmark GRU")
                line(a,hs,[num(ref[p,str(h),"correlated"],"energy") for h in hs],0,"Correlated Gaussian")
            else:
                for idx,m in enumerate(("Gaussian persistence","direct48")):
                    y=[np.mean([num(r,k) for r in rr if r["system"]==p and r["model"]==m and r["horizon"]==str(h) and r["variable"]=="all"]) for h in hs]
                    assert np.isfinite(y).all()
                    line(a,hs,y,(0,4)[idx],("Gaussian persistence","Direct GRU")[idx])
                if i==1:a.axhline(.95,color="#777",ls="--",lw=.8)
            if j==0:a.set_ylabel(("CRPS","95% coverage","95% width","Energy Score")[i])
            if i==3:a.set_xlabel("Forecast prefix (h)")
    handles,labels=ax[0,0].get_legend_handles_labels()
    h,l=ax[3,0].get_legend_handles_labels()
    fig.legend(handles+h,labels+l,ncol=2,loc="lower center",frameon=False)
    fig.tight_layout(rect=(0,.085,1,1));save(fig,"audit_probability_horizons")

    projection=lookup(rows_p("TRACE_PROJECTION_ANALYTIC_RESULTS.csv"),"system","reference","projection")
    fig,axes=plt.subplots(1,2,figsize=(8,3.15))
    a=axes[0]
    paired_crps=lookup(rows_p("TRACE_DIRECT_MARGINAL_PAIRED.csv"),"system")
    for j,p in enumerate(PARTS):
        values=[np.mean([num(row,"CRPS") for row in rr if row["system"]==p and row["model"]==model and row["horizon"]=="48" and row["variable"]=="all"]) for model in ("direct48","Gaussian persistence")]
        row=paired_crps[p,]
        paired=[num(row,k) for k in ("adjusted_low","adjusted_high")]
        delta=num(row,"difference")
        assert abs(delta-(values[0]-values[1]))<1e-10
        a.errorbar(delta,j,xerr=[[delta-paired[0]],[paired[1]-delta]],fmt="^",color=COLOR[4],capsize=3)
    a.set_yticks([0,1],["Set A","Set B"]);a.invert_yaxis()
    a.axvline(0,color="#777",lw=.8)
    a.set_xlabel("Direct − Gaussian persistence")
    a.set_title("48-hour marginal CRPS")
    a=axes[1]
    for j,key in enumerate(("independent Gaussian","correlated Gaussian")):
        y=[100*num(projection[p,key,"mean"],"analytic_coverage") for p in PARTS]
        bars=a.bar(np.arange(2)+(j-.5)*.34,y,.32,color=("#7b7b7b","#526383")[j],
                   label=("Independent","Correlated")[j])
        a.bar_label(bars,fmt="%.1f%%",padding=2,fontsize=8)
    a.axhline(90,color="#555",ls="--",lw=.8,label="Nominal 90%")
    a.set_ylim(0,104);a.set_xticks([0,1],["Set A","Set B"])
    a.set_ylabel("Empirical coverage (%)")
    a.set_title("Mean-projection coverage")
    a.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3)
    fig.tight_layout();save(fig,"final_probabilistic")
    subprocess.run([sys.executable, str(ROOT / "render_gru_configurations.py"), str(OUT / "deepened_2.pdf")], check=True)

    fig,ax=plt.subplots(figsize=(8,2.4))
    ax.axvspan(-4,0,color="#eaf1f5");ax.axvline(0,color="#444",ls="--")
    ax.plot([0,8,16,24,32,40,48],[.5,.57,.45,.60,.59,.65,.71],color=COLOR[4],label="Illustrative forecast")
    ax.scatter([-4,-2,0,8,24,36,48],[.39,.47,.50,.53,.61,.57,.73],color="#222",label="Observed rows")
    ax.scatter([16,32,40],[.30]*3,marker="x",color="#888",label="Missing future rows (rug)")
    ax.annotate("lag d",(24,.79),(8,.79),arrowprops={"arrowstyle":"<->"})
    ax.annotate("endpoint",(48,.73),(42,.87),arrowprops={"arrowstyle":"->"})
    ax.text(16,.40,"Prefix through h = 24 h",ha="center",fontsize=9)
    ax.set(xlabel="Lead k relative to origin o (hours)",ylabel="Synthetic level",ylim=(.24,.94),xticks=[0,8,16,24,36,48])
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.51),ncol=3,frameon=False)
    fig.tight_layout();save(fig,"audit_time_support")

    inventory=[]
    for r in sr: inventory.append(("common point",r["model"],r["partition"],r["metric"],r["horizon"]))
    for r in pr: inventory.append(("prefix",r["configuration"],r["system"],r["estimand"],r["horizon"]))
    for r in mr: inventory.append(("increment",r["configuration"],r["system"],"lag "+r["lag"],r["horizon"]))
    for r in rr:
        if r["variable"]=="all":inventory.append(("analytic marginal",r["model"],r["system"],"CRPS / NLL / coverage / width",r["horizon"]))
    for r in hist.values():inventory.append(("stochastic expanded","benchmark GRU",r["partition"],"CRPS / Energy / coverage / width",r["horizon"]))
    for r in ref.values():inventory.append(("stochastic expanded",r["reference"],r["partition"],"CRPS / Energy",r["horizon"]))
    for r in rows_p("TRACE_PROJECTION_ANALYTIC_RESULTS.csv"):
        inventory.append(("Gaussian projection",r["reference"],r["system"],r["projection"],"48"))
    for name in ("historical_endpoint_horizons.csv","probabilistic_results.csv","deterministic_results.csv"):
        legacy=Path("revision/manuscript_consolidated/public_package/results")
        possible=list(legacy.glob("*/"+name))
        if not possible:continue
        for r in read(possible[0]):
            p=r.get("partition") or r.get("system") or r.get("dataset")
            m=r.get("model") or r.get("configuration")
            h=r.get("horizon") or r.get("horizon_hours")
            if p and m and h:inventory.append((name,m,p,r.get("metric") or "source scores",h))
    with (OUT/"available_results.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.writer(stream);w.writerow(["family","configuration","system","property","evaluated_horizon_h"])
        w.writerows(sorted(set(inventory)))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregates", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.aggregates, args.benchmark, args.output)
