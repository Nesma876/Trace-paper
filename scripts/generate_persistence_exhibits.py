import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, source = map(Path, sys.argv[1:])
(out / "figures").mkdir(parents=True, exist_ok=True)
def read(name):
    with (source / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))
models = dict(point="Point mass",gaussian="Gaussian marginal",correlated="Correlated Gaussian",
              linear_ar="Linear AR",gru="GRU",transformer="Transformer",rssm="RSSM")
systems = dict(internal="Set A", external="Set B")
cmp = read("probabilistic_baseline_comparisons")
adj = read("probabilistic_baseline_multiplicity")
parts = read("probabilistic_score_decomposition")
det = read("matched_panel_deterministic_results")
assert (len(cmp), len(adj), len(parts)) == (192,16,176)
assert (sum(float(r["simultaneous_ci_high"])<0 for r in adj),
        sum(float(r["simultaneous_ci_low"])>0 for r in adj)) == (0,5)
score={(r["partition"],r["model"],int(r["horizon"]),r["metric"]):float(r["score"]) for r in parts}
point={(r["partition"],r["model"],int(r["horizon"]),r["metric"]):float(r["value"]) for r in det if r["representation"]=="recursive_prediction"}
def table(name, label, caption, spec, header, rows):
    lines=[r"\begin{table}[ht]",r"\centering\small",f"\\caption{{{caption}}}\\label{{{label}}}",
           f"\\begin{{tabular}}{{{spec}}}",r"\toprule",header+r" \\",r"\midrule"]
    lines += [" & ".join(map(str,row))+r" \\" for row in rows]
    lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    (out / (name+".tex")).write_text("\n".join(lines)+"\n", encoding="utf-8")
table("table_strong_scores","tab:strong","48-hour scores on the original stochastic panels. Lower is better.",
      "lrrrr","Forecast & Set A CRPS & Set A ES & Set B CRPS & Set B ES",
      [[title]+[f"{score[s,m,48,q]:.4f}" for s in systems for q in ("crps","energy")] for m,title in models.items()])
table("table_adjusted","tab:adjusted","All 48-hour principal contrasts (learned minus reference). CRPS uses marginal Gaussian persistence and ES uses correlated Gaussian persistence. Intervals target simultaneous 95\\% coverage.",
      "lllrl","System & Model & Score & Difference & Adjusted interval",
      [(systems[r["partition"]],models[r["model"]],"CRPS" if r["metric"]=="crps" else "ES",
        f'{float(r["difference"]):+.4f}',f'[{float(r["simultaneous_ci_low"]):+.4f}, {float(r["simultaneous_ci_high"]):+.4f}]')
       for r in sorted(adj,key=lambda r:(r["partition"]=="external",r["model"],r["metric"]))])
table("table_matched","tab:matched","Deterministic 48-hour scores on the same origins and masks used for probabilistic scoring. MAE is pooled across prefix cells. RMSE is averaged over patients. Predictive scores on these panels appear in Table~\\ref{tab:strong}.",
      "llrrr","System & Forecast & Endpoint MacroMAE & Prefix MAE & Masked RMSE",
      [[systems[s],models[m]]+[f"{point[s,m,48,q]:.4f}" for q in ("endpoint_state_macro_mae","prefix_mae","masked_trajectory_rmse")]
       for s in systems for m in ("point","linear_ar","gru","transformer","rssm")])
table("table_matched_temporal","tab:matchedtemporal","Descriptive 48-hour temporal diagnostics on the stochastic panels. DynamicMAE averages changes over observed adjacent pairs within variable before macro aggregation. The variance ratio averages defined within-variable ratios.",
      "llrr","System & Forecast & DynamicMAE & First-difference variance ratio",
      [[systems[s],models[m]]+[f"{point[s,m,48,q]:.4f}" for q in ("dynamic_mae","first_difference_variance_ratio")]
       for s in systems for m in ("point","linear_ar","gru","transformer","rssm")])
colors=dict(zip(models,["#666666","#227659","#A47718","#805A9D","#096E79","#3877AF","#B55335"]))
fig,axes=plt.subplots(4,2,figsize=(8.5,9),layout="constrained")
for i,(s,q) in enumerate((s,q) for s in systems for q in ("crps","energy")):
    for ax, keys in zip(axes[i],[[m for m in models if m!="linear_ar"],["point","gaussian","correlated","linear_ar"]]):
        for m in keys:
            ax.plot([4,12,24,48],[score[s,m,h,q] for h in [4,12,24,48]],"o-",label=models[m],color=colors[m],ms=3)
        ax.set_title(systems[s]+" · "+("CRPS" if q=="crps" else "Masked Energy Score"),fontsize=10)
        ax.set_xticks([4,12,24,48])
        ax.grid(axis="y",alpha=.18)
for ax in axes[-1]: ax.set_xlabel("Forecast prefix (hours)")
for ax in axes[0]: ax.legend(fontsize=9,frameon=False,ncol=2)
fig.savefig(out/"figures"/"probabilistic_references.pdf", metadata={"CreationDate": None})
plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(8.5,5),layout="constrained")
for i,q in enumerate(("crps","energy")):
    for j,ar in enumerate((False,True)):
        ax=axes[i,j]
        rows=[r for s in systems for r in adj if r["partition"]==s and r["metric"]==q and (r["model"]=="linear_ar")==ar]
        for y,r in enumerate(rows):
            d,l,u=(float(r[k]) for k in ("difference","simultaneous_ci_low","simultaneous_ci_high"))
            ax.hlines(y,l,u,color=colors[r["model"]]); ax.plot(d,y,"o",color=colors[r["model"]])
        ax.axvline(0,ls="--",c=".5")
        ax.set_yticks(range(len(rows)),[systems[r["partition"]]+" · "+models[r["model"]] for r in rows],fontsize=8)
        ax.invert_yaxis()
        ax.set_title(("CRPS" if q=="crps" else "Masked Energy Score")+(" · AR scale" if ar else ""),fontsize=10)
        ax.set_xlabel("Learned minus Gaussian persistence",fontsize=8)
fig.savefig(out/"figures"/"strong_reference_contrasts.pdf", metadata={"CreationDate": None})
plt.close(fig)
