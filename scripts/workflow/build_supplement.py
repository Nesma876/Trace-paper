import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit_inputs import root,read,write

SYSTEMS=("internal","external")
COL={"internal":"#176486","external":"#a54812"}

def make_table(name,header,rows,caption):
    clean=lambda x:str(x).replace("%",r"\%").replace("_",r"\_")
    out=[r"\begin{table}[htbp]\centering\small",r"\caption{"+caption+"}",
         r"\begin{tabular}{"+"l"*len(header)+"}",r"\toprule",
         " & ".join(map(clean,header))+r" \\",r"\midrule"]
    out+=[" & ".join(map(clean,row))+r" \\" for row in rows]
    out+=[r"\bottomrule\end{tabular}\end{table}"]
    (root/f"{name}.tex").write_text("\n".join(out)+"\n",encoding="utf-8")

def merge(name,files):
    contents=[read(file) for file in files]
    if not contents or not contents[0]: return []
    combined=[row for seq in contents for row in seq]
    write(name,[list(combined[0]),*[list(r.values()) for r in combined]])
    return combined

def replay_table():
    names=("TRACE_MULTISCALE_DYNAMIC_RESULTS","TRACE_PREFIX_LEVEL_RESULTS","TRACE_TEMPORAL_VARIATION_DIAGNOSTICS",
           "TRACE_WEIGHTING_EXACT_VARIABLES")
    for name in names:
        files=[root/f"{name}_{p}.csv" for p in SYSTEMS]
        if name=="TRACE_WEIGHTING_EXACT_VARIABLES":
            data=[(p,x) for p,file in zip(SYSTEMS,files) for x in read(file)]
            write(f"{name}.csv",[["system",*data[0][1].keys()],*[[p,*x.values()] for p,x in data]])
        else:
            merge(f"{name}.csv",files)
    rows=merge("TRACE_WEIGHTING_ENDPOINT_FINAL.csv",[root/f"TRACE_WEIGHTING_REPLAY_{p}.csv" for p in SYSTEMS])
    phase=merge("TRACE_DIRECT_RECURSIVE_TEMPORAL.csv",[root/f"TRACE_DIRECT_RECURSIVE_TEMPORAL_{p}.csv" for p in SYSTEMS])
    def f(row,k): return float(row[k])
    make_table("final_weights",["Set","Endpoint weighting","Direct","Point","Difference","Adjusted interval"],
               [("A" if r["system"]=="internal" else "B",
                 {"macro":"Variable macro","patient_balanced":"Patient-balanced","observation_weighted":"Observation-weighted"}[r["estimand"]],
                 f'{f(r,"direct"):.3f}',f'{f(r,"point"):.3f}',f'{f(r,"difference"):+.3f}',
                 f'[{f(r,"adjusted_low"):+.3f}, {f(r,"adjusted_high"):+.3f}]') for r in rows],
               "Direct minus point persistence at 48 hours. Six post-hoc patient-and-seed bootstrap contrasts, adjusted jointly. Values are in standardized units.")
    fig,ax=plt.subplots(figsize=(7,2.1))
    ax.axvline(0,color="#555",lw=1)
    for i,r in enumerate(rows):
        if i==3:ax.axhline(2.5,color="#bbb",lw=.8)
        d=f(r,"difference")
        lo,hi=(f(r,k) for k in ("adjusted_low","adjusted_high"))
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt="o",capsize=3,color=COL[r["system"]])
    ax.set_yticks(range(6),["A Â· variable","A Â· patient","A Â· cell","B Â· variable","B Â· patient","B Â· cell"])
    ax.set_xlabel("Direct âˆ’ persistence endpoint error"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(root/"figures/final_weighting.pdf");plt.close(fig)
    subset=[r for r in phase if r["horizon"]=="48" and r["metric"]!="prefix"]
    fig,ax=plt.subplots(figsize=(6.3,2.35))
    ax.axhline(0,color="#555",lw=1)
    for p,label,off in (("internal","Set A",-.08),("external","Set B",.08)):
        r=[v for v in subset if v["system"]==p]
        y=np.array([f(t,"difference") for t in r])
        lo=np.array([f(t,"ci_low") for t in r]); hi=np.array([f(t,"ci_high") for t in r])
        x=np.arange(len(r))+off
        ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="o",capsize=3,color=COL[p],label=label)
    ax.set_xticks(range(4),["1 h","4 h","8 h","12 h"])
    ax.set(xlabel="Lag within 48-hour prefix",ylabel="Direct âˆ’ recursive")
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(root/"figures/final_multiscale.pdf");plt.close(fig)
    make_table("final_lags",["Set","Lag","Direct","Recursive","Difference","Pointwise interval"],
        [(("A" if r["system"]=="internal" else "B"),r["metric"]+" h",f'{f(r,"direct"):.3f}',
          f'{f(r,"recursive"):.3f}',f'{f(r,"difference"):+.3f}',f'[{f(r,"ci_low"):+.3f}, {f(r,"ci_high"):+.3f}]') for r in subset],
          "Direct versus recursive error in observed increments at 48 hours. The sensitivity intervals are pointwise.")
    return rows,phase

def figure_regimes():
    data=read(root/"TRACE_OBSERVATION_REGIME_ANALYSIS.csv")
    fig,axes=plt.subplots(1,2,figsize=(7,2.55),sharey=True)
    for ax,kind,title in zip(axes,("density","age"),("Context density","Time since last observation")):
        ax.axhline(0,color="#555",lw=1)
        for part,off in zip(SYSTEMS,(-.08,.08)):
            vals=[r for r in data if r["system"]==part and r["regime"]==kind]
            ax.scatter(np.arange(len(vals))+off,[float(r["difference"]) for r in vals],color=COL[part],label=("Set A" if part=="internal" else "Set B"))
        ax.set_xticks(range(len(vals)),[r["stratum"] for r in vals]);ax.set_title(title)
    axes[0].set_ylabel("Direct âˆ’ persistence endpoint error")
    axes[-1].legend(frameon=False,ncol=2)
    fig.tight_layout();fig.savefig(root/"figures/final_observation_regimes.pdf");plt.close(fig)

def figure_variable_sensitivity():
    data=read(root/"TRACE_LEAVE_ONE_VARIABLE_OUT.csv")
    fig,axes=plt.subplots(1,2,figsize=(7,2.7),sharey=True)
    for position,(ax,metric,title) in enumerate(zip(axes,("state","dynamic"),("Endpoint","Adjacent change"))):
        ax.axvline(0,color="#555",lw=1)
        for i,cmp in enumerate(("persistence","rolling4","damped","aligned_recursive")):
            for part,off in zip(SYSTEMS,(-.13,.13)):
                r=[v for v in data if (v["system"],v["metric"],v["comparator"])==(part,metric,cmp)]
                vals=[float(v["without_variable_effect"]) for v in r]
                full=float(r[0]["full_effect"])
                ax.plot([min(vals),max(vals)],[i+off,i+off],color=COL[part],lw=3)
                ax.scatter(full,i+off,color=COL[part],s=20,edgecolors="white",linewidths=.6)
        ax.set_yticks(range(4),["Point","Rolling mean","Damped","Recursive GRU"])
        ax.set_title(title);ax.set_xlabel("Direct âˆ’ comparator")
    fig.tight_layout();fig.savefig(root/"figures/final_leave_one_out.pdf");plt.close(fig)

def figure_contributions():
    data=read(root/"TRACE_WEIGHTING_EXACT_VARIABLES.csv")
    fig,axes=plt.subplots(1,2,figsize=(7,2.9))
    for p,label in zip(SYSTEMS,("Set A","Set B")):
        r=[v for v in data if v["system"]==p]
        n=np.array([float(v["observed_cells"]) for v in r])
        d=np.array([float(v["observation_weighted"]) for v in r])
        axes[0].scatter(n,d*n.sum()/n,label=label,color=COL[p],s=14)
    axes[0].axhline(0,color="#555",lw=1)
    axes[0].set(xscale="log",xlabel="Observed endpoint cells per variable",ylabel="Direct âˆ’ persistence MAE")
    axes[0].legend(frameon=False)
    r=sorted([v for v in data if v["system"]=="external"],key=lambda v:abs(float(v["observation_weighted"])),reverse=True)[:6][::-1]
    y=np.arange(len(r));axes[1].axvline(0,color="#555",lw=1)
    for i,(k,label) in enumerate((("macro","Variable"),("patient_balanced","Patient"),("observation_weighted","Cell"))):
        axes[1].scatter([float(v[k]) for v in r],y+(i-1)*.18,label=label,s=14)
    axes[1].set_yticks(y,[v["variable"] for v in r])
    axes[1].set_xlabel("Signed contribution in Set B");axes[1].legend(frameon=False,fontsize=7)
    fig.tight_layout();fig.savefig(root/"figures/final_variable_contributions.pdf");plt.close(fig)

def figure_probability():
    effects=read(root/"TRACE_DIRECT_MARGINAL_PAIRED.csv")
    gaussian=read(root/"TRACE_PROJECTION_ANALYTIC_RESULTS.csv")
    fig,axes=plt.subplots(1,2,figsize=(7,2.4))
    axes[0].axvline(0,color="#555",lw=1)
    for i,r in enumerate(effects):
        delta,lo,hi=(float(r[k]) for k in ("difference","adjusted_low","adjusted_high"))
        axes[0].errorbar(delta,i,xerr=[[delta-lo],[hi-delta]],fmt="o",capsize=3,color=COL[r["system"]])
    axes[0].set_yticks([0,1],["Set A","Set B"]);axes[0].set_xlabel("Direct âˆ’ Gaussian 48 h CRPS")
    axes[0].set_title("Marginal score, adjusted")
    axes[1].axhline(.9,color="#555",lw=1,ls="--")
    for p,label,off in zip(SYSTEMS,("Set A","Set B"),(-.09,.09)):
        r=[x for x in gaussian if x["system"]==p and x["projection"]=="mean"]
        axes[1].scatter(np.arange(2)+off,[float(x["analytic_coverage"]) for x in r],label=label,color=COL[p])
    axes[1].set_xticks(range(2),["Independent","Correlated"])
    axes[1].set(ylim=(0,1.02),ylabel="Coverage",title="Gaussian mean projection")
    axes[1].legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(root/"figures/final_probabilistic.pdf");plt.close(fig)

def make_results():
    (root/"figures").mkdir(exist_ok=True)
    weights,phase=replay_table()
    figure_regimes()
    figure_variable_sensitivity()
    figure_contributions()
    figure_probability()
    stat=read(root/"TRACE_SYSTEM_INTERACTION.csv")[0]
    info=[r for r in phase if r["horizon"]=="48"]
    def fmt(x):return f"{float(x):+.3f}"
    table={(r["system"],r["metric"]):r for r in info}
    pt=" and ".join(fmt(table[p,"prefix"]["difference"]) for p in SYSTEMS)
    lags=" and ".join("/".join(fmt(table[p,str(k)]["difference"]) for k in (1,4,8,12)) for p in SYSTEMS)
    text=f"""The frozen replay verifies the archived 1-hour change error on identical support (absolute numerical tolerance $5\\times10^{{-6}}$). For mean error over observed levels in the 48-hour prefix, direct minus recursive was {pt} in Sets A and B. The point differences for 1-, 4-, 8- and 12-hour increments were {lags}, respectively. The temporal comparison depends both on lag and on which target pairs are observed. We report the fixed-lag results on their separate supports rather than extrapolating them to a common latent trajectory.
"""
    (root/"final_temporal_text.tex").write_text(text,encoding="utf-8")
    (root/"final_interaction_text.tex").write_text(
        f"The exploratory between-system contrast on {stat['common_variables']} common endpoint variables was {fmt(stat['b_minus_a'])} "
        f"(95\\% interval [{fmt(stat['ci_low'])}, {fmt(stat['ci_high'])}]). Patient clusters were sampled independently by system and seed labels jointly. This contrast conditions on the forecast protocols and observed support of two systems within one benchmark.\n",encoding="utf-8")
if __name__=="__main__":
    plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
    make_results()
