"""Render the TRACE protocol schematic from its presentation specification."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def render_protocol(output):
    with plt.rc_context({"pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(8, 4.9))
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.set(xlim=(0, 100), ylim=(0, 100))
        ax.axis("off")

        def box(x, y, w, h, title, detail="", color="#edf3f6"):
            ax.add_patch(FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=.25,rounding_size=.85",
                         facecolor=color, edgecolor="#284e64", lw=.85))
            ax.text(x + w/2, y + h*(.69 if detail else .5), title,
                    ha="center", va="center", color="#163b50", fontsize=10, weight="bold")
            if detail:
                ax.text(x + w/2, y + h*.31, detail, ha="center", va="center", fontsize=8.5)

        def arrow(x, y, x2, y2):
            ax.annotate("", (x2,y2), (x,y), arrowprops={"arrowstyle":"->",
                        "color":"#284e64", "lw":.9, "shrinkA":0, "shrinkB":0})

        box(21,86,58,11,"Partially observed clinical histories",
            "Physiological values · observation masks · measurement age")
        box(4,65,44,17,"Learned forecasting configurations",
            "Direct and recursive forecasting\nOther benchmark configurations")
        box(52,65,44,17,"Qualified references",
            "Point persistence · rolling mean · damped persistence\nIndependent and correlated Gaussian persistence","#f6f0e5")
        box(18,50,64,11,"Matched observed support",
            "Paired patients · common origins · observed target masks")
        box(4,29,30,16,"Temporal scale",
            "Endpoint and prefix level error\nObserved increments at multiple lags")
        box(35,29,30,16,"Aggregation estimands",
            "Variable-macro · patient-balanced\nObservation-weighted")
        box(66,29,30,16,"Predictive uncertainty",
            "Marginal CRPS · coverage · sharpness\nJoint projections where supported")
        box(4,12,92,13,"Robustness and inference",
            "Patient-cluster resampling · cross-system evaluation\nVariable and observation-regime sensitivities · evidence qualification")
        box(18,2,64,7,"Evidence-qualified predictive improvement",color="#daede9")
        for coordinates in [(33,86,27,82),(67,86,73,82),(27,65,37,61),(73,65,63,61),
                            (19,50,19,45),(50,50,50,45),(81,50,81,45),
                            (19,29,19,25),(50,29,50,25),(81,29,81,25),(50,12,50,9)]:
            arrow(*coordinates)
        fig.savefig(output)
        plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render_protocol(parser.parse_args().output)
