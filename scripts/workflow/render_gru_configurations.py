"""Render the final TRACE GRU configuration diagram as a vector PDF."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def render_configuration(output):
    fig, ax = plt.subplots(figsize=(8, 3.75), layout="constrained")
    ax.set(xlim=(0, 100), ylim=(0, 50))
    ax.axis("off")
    plt.rcParams["pdf.fonttype"] = 42

    def box(x, y, w, h, content, fill="#edf1f4", size=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.35",
                                   facecolor=fill, edgecolor="#607589", linewidth=.7))
        ax.text(x+w/2, y+h/2, content, ha="center", va="center", fontsize=size,
                color="#1e303e", linespacing=1.28)

    def arrow(x, y, x2, y2, head=True):
        ax.annotate("", (x2,y2), (x,y),
                    arrowprops=dict(arrowstyle="->" if head else "-", color="#496075",
                                    linewidth=.9, shrinkA=0, shrinkB=0))

    box(1, 41, 34, 7, "Observed origin context • 4 × 99")
    box(42, 41, 24, 7, "Shared GRU encoder")
    arrow(35.5, 44.5, 41.5, 44.5)
    arrow(54, 40.5, 54, 37, False)
    arrow(34, 37, 83, 37, False)
    arrow(34, 37, 34, 34.5)
    arrow(83, 37, 83, 34.5)
    box(1, 26, 65, 8, "Recursive head • 65,090 model parameters\nPredict one step → reinsert mean → repeat", "#e7f2f8")
    box(69, 26, 30, 8, "Direct head • 266,720 parameters\n48 leads in one pass", "#fff1e6")
    for x in (17,51,84):
        arrow(x,25.5,x,22.5)
    box(1, 7, 33, 15, "One-step Gaussian NLL • lead 1\nSame training path, two selections:\n1. One-step validation NLL\n2. 48 h rollout MacroMAE", "#e7f2f8", 8.6)
    box(37, 7, 29, 15, "Recursive multi-step NLL\nSelected unroll: 6 steps\nSelection: 48 h rollout\nMacroMAE", "#e7f2f8", 8.6)
    box(69, 7, 30, 15, "Direct multi-horizon NLL\nTargets: all 48 leads\nSelection: 48 h endpoint\nMacroMAE", "#fff1e6", 8.6)
    ax.text(50, 2.4, "All fits: 1,500 updates. Computation per update differs.",
            ha="center", va="center", fontsize=9, color="#1e303e")
    fig.savefig(output)
    plt.close(fig)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render_configuration(parser.parse_args().output)
