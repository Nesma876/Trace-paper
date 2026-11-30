"""Regenerate the R6bis vector figures from verified aggregate tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
COLORS = {"linear_ar": "#0072B2", "gru": "#009E73", "transformer": "#D55E00",
          "rssm": "#7A5195", "persistence": "#222222"}
NAMES = {"linear_ar": "AR", "gru": "GRU", "transformer": "Transformer",
         "rssm": "RSSM", "persistence": "Persistence"}
SETS = {"internal": "Set A", "external": "Set B"}
HOURS = (4, 12, 24, 48)


def read(name):
    with (HERE.parent / 'results' / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def framework():
    fig, ax = plt.subplots(figsize=(8.8, 5.0), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    rows = [
        (.94, .09, "Partially observed clinical trajectories", "Patient histories · forecast origins · observed target masks"),
        (.77, .11, "Forecast representations", "Recursive means     |     Sampled path distributions     |     Persistence"),
        (.58, .16, "Five TRACE evaluation axes", "One-step fit     |     Endpoint state fidelity     |     Temporal fidelity\nConditional uncertainty and sample scores     |     Observation-density sensitivity"),
        (.36, .14, "Paired inference and robustness", "Common support · patient and seed pairing\nCohort rules · aggregation · held-out hospital system"),
        (.16, .11, "Multidimensional evaluation profile", "Scores · contrasts · intervals · contributing patients and observations"),
    ]
    for i, (y, h, heading, body) in enumerate(rows):
        bg = "#E6F0F5" if i % 2 == 0 else "#F1F4F6"
        ax.add_patch(FancyBboxPatch((.08, y-h/2), .84, h, boxstyle="round,pad=.012",
                                   ec="#355268", fc=bg, lw=1.15))
        ax.text(.5, y+.025, heading, ha="center", va="center", fontsize=12, weight="bold", color="#16334A")
        ax.text(.5, y-.025, body, ha="center", va="center", fontsize=9.4, color="#233746")
        if i < len(rows)-1:
            next_y, next_h = rows[i+1][:2]
            ax.annotate("", (.5, next_y+next_h/2+.013), (.5, y-h/2-.013),
                        arrowprops=dict(arrowstyle="-|>", color="#355268", lw=1.1))
    save(fig, "framework")


def forest():
    data = read("deterministic/adjusted_48h_comparisons.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.9), width_ratios=(1.6, 1), layout="constrained")
    for row, (metric, label) in enumerate((("state_mae", "Endpoint State MacroMAE"),
                                            ("dynamic_mae", "Rollout DynamicMAE"))):
        for col, models in enumerate((("gru", "transformer", "rssm"), ("linear_ar",))):
            ax = axes[row, col]
            for idx, model in enumerate(models):
                for j, part in enumerate(SETS):
                    record, = [r for r in data if (r["metric"], r["model"], r["partition"]) == (metric, model, part)]
                    y = idx + (j-.5)*.26
                    lo, hi, score = (float(record[x]) for x in ("adjusted_low", "adjusted_high", "difference"))
                    ax.hlines(y, lo, hi, lw=1.7, color=COLORS[model])
                    ax.scatter(score, y, marker=("s", "o")[j], color=COLORS[model], s=28, zorder=3)
            ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
            ax.set_ylim(len(models)-.45, -.55)
            ax.grid(axis="x", alpha=.25)
            ax.set_title(label + (" · neural models" if col == 0 else " · AR"), fontsize=10)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
    fig.supxlabel("Learned minus persistence (normalized units). Positive favors persistence.", fontsize=10)
    handles = [Line2D([], [], color=".2", marker=m, linestyle="none", label=s)
               for m,s in (("s","Set A"),("o","Set B"))]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)
    save(fig, "forest")


def probabilistic():
    data = read("probabilistic/probabilistic_results.csv")
    fig, axes = plt.subplots(4, 2, figsize=(8.4, 8.0), layout="constrained")
    handles = {}
    for j, (part, metric) in enumerate((p, q) for p in SETS for q in ("crps", "energy")):
        for i, models in enumerate((("gru", "transformer", "rssm", "persistence"),
                                    ("linear_ar", "persistence"))):
            ax = axes[j, i]
            for offset, model in enumerate(models):
                arr = sorted((r for r in data if (r["partition"], r["metric"], r["model"])
                              == (part, metric, model)), key=lambda r: int(r["horizon"]))
                vals = [float(r["score"]) for r in arr]
                low = [max(0, v-float(r["ci_low"])) for v, r in zip(vals, arr)]
                high = [max(0, float(r["ci_high"])-v) for v, r in zip(vals, arr)]
                handles[model] = ax.errorbar([h+.6*(offset-(len(models)-1)/2) for h in HOURS],
                             vals, yerr=[low, high], color=COLORS[model],
                             marker={"linear_ar":"^","gru":"o","transformer":"s","rssm":"D","persistence":"x"}[model],
                             ls="--" if model == "persistence" else "-", ms=3.2, lw=1.1, capsize=1.8)
            ax.set_xticks(HOURS)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f'{SETS[part]} · {"CRPS" if metric=="crps" else "Masked energy"}'
                         + (" · AR scale" if i else ""), fontsize=10)
            if j == 3:
                ax.set_xlabel("Horizon (hours)", fontsize=9)
            if i == 0:
                ax.set_ylabel("Normalized score")
    fig.legend([handles[m] for m in NAMES], [NAMES[m] for m in NAMES],
               loc="outside upper center", ncols=5, frameon=False)
    save(fig, "probabilistic")


def temporal():
    sample = read("temporal_fidelity/observed_variability.csv")
    summaries = read("deterministic/deterministic_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.2), layout="constrained")
    keep = ("persistence", "gru", "transformer", "rssm")
    for i, part in enumerate(SETS):
        points = sorted((r for r in sample if r["partition"] == part and r["model"] == "persistence"
                         and r["variable"] == "all" and int(r["variability_tercile"]) >= 0),
                        key=lambda r: int(r["variability_tercile"]))
        axes[0].plot(range(3), [float(r["dynamic_mae"]) for r in points],
                     marker="o", ls=("-", "--")[i], label=SETS[part])
        for j, model in enumerate(keep):
            r, = [r for r in summaries if (r["partition"],r["scope"],r["horizon"],r["density"],r["model"])
                  == (part,"fixed_48","48","all",model)]
            axes[1].scatter(j+(i-.5)*.14,float(r["change_variance_ratio"]), marker=("s","o")[i],
                            color=COLORS[model])
    axes[0].set_xticks(range(3), ("Low", "Middle", "High"))
    axes[0].set(xlabel="Observed variability stratum", ylabel="Pooled persistence change MAE")
    axes[0].legend(frameon=False)
    axes[1].set_xticks(range(4),[NAMES[m] for m in keep],rotation=15)
    axes[1].set_ylabel("First-difference variance ratio")
    axes[1].legend(handles=[Line2D([],[],color=".2", marker=m, linestyle="none",label=label)
                            for m,label in zip(("s","o"),SETS.values())],frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    save(fig, "temporal")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    framework()
    forest()
    probabilistic()
    temporal()
