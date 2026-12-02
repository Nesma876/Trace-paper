"""Reconcile shipped aggregates and render RSSM training diagnostics."""
import argparse
import csv
import io
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEEDS = (17, 23, 31, 43, 59)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save_svg(figure, path):
    buffer = io.StringIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.writelines(line.rstrip() + "\n" for line in buffer.getvalue().splitlines())


def release_inventory(output_dir):
    rows = read_csv(ROOT / "RESULTS_VERIFICATION.csv")
    names = {"v4_internal": "internal", "v4_external": "external"}
    for row in rows:
        parts = Path(row["artifact_path"]).parts
        row["release_artifact"] = ""
        row["release_evidence"] = "historical receipt only"
        if parts[1] in names and parts[2] in {"tables", "analysis"}:
            folder = "results" if parts[2] == "tables" else "statistics"
            candidate = ROOT / folder / names[parts[1]] / parts[-1]
            if candidate.exists():
                row["release_artifact"] = candidate.relative_to(ROOT).as_posix()
                row["release_evidence"] = "aggregate available"
        model = row["model"]
        row["frozen_configuration"] = "configs/physionet2019/INTERNAL_MODELLING.json"
        row["checkpoint_lineage"] = (
            "all five validation-selected seeds per architecture; frozen_seed_checkpoint_manifest.json"
            if parts[1] in names and parts[2] == "tables" else "not applicable"
        )
        row["pipeline"] = {
            "v4_internal": "src/trace/physionet2019/internal_training.py; internal_evaluation.py; internal_reporting.py",
            "v4_external": "src/trace/physionet2019/external_evaluation.py; external_reporting.py",
        }.get(parts[1], "src/trace/physionet2019/pipeline.py")
        if parts[-1] == "jbi_48h_dynamic_paired_ci.csv" and model == "transformer-rssm":
            row["release_evidence"] = "point matches; released CI differs"
    with (output_dir / "R0_experiment_inventory.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    train = read_csv(ROOT / "results/internal/jbi_core_training_status.csv")
    one = read_csv(ROOT / "results/internal/jbi_one_step_performance.csv")
    for model in ("linear_ar", "gru", "transformer", "rssm"):
        values = [float(r["validation_nll"]) for r in train if r["model"] == model]
        mae = [float(r["normalized_macro_mae"]) for r in one
               if r["model"] == model and r["cohort"] == "common_48h"]
        print(model, len(values), statistics.mean(values), statistics.stdev(values), statistics.mean(mae))


def training_figure(output_dir):
    import matplotlib.pyplot as plt

    logs = [json.loads((ROOT / "results/training_logs" / f"rssm_{seed}.json").read_text()) for seed in SEEDS]
    axes = (
        ("total", "Training objective"), ("reconstruction", "Posterior reconstruction NLL"),
        ("kl", "Latent KL"), ("validation_nll", "Validation plug-in NLL"),
        ("validation_mae", "Validation micro-MAE"),
    )
    colors = ("#0072b2", "#d55e00", "#009e73", "#7a5195", "#986a00")
    styles = ("-", "--", "-.", ":", (0, (5, 2, 1, 2, 1, 2)))
    fig, panels = plt.subplots(3, 2, figsize=(9.0, 6.6), layout="constrained")
    fig.suptitle("Frozen RSSM training dynamics on Set A", fontsize=15)
    for panel, (key, title) in zip(panels.flat, axes):
        for seed, log, color, style in zip(SEEDS, logs, colors, styles):
            panel.plot([r["epoch"] for r in log], [r[key] for r in log],
                       label=f"Seed {seed}", color=color, linestyle=style, linewidth=1.5)
        panel.axvline(1, color="0.35", linestyle="--", linewidth=1, label="Selected checkpoint")
        panel.set(title=title, xlabel="Epoch", xticks=(1, 5, 10, 15, 21), xlim=(0.5, 21.5))
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", color="0.88")
    panel = panels.flat[-1]
    panel.axis("off")
    panel.legend(*panels.flat[0].get_legend_handles_labels(), loc="center", ncols=2, frameon=False)
    save_svg(fig, output_dir / "R1_training_curves.svg")
    plt.close(fig)


def gradient_figure(output_dir, diagnostic_log):
    import matplotlib.pyplot as plt

    rows = read_csv(diagnostic_log)
    epochs = [int(r["epoch"]) for r in rows]
    fig, axis = plt.subplots(figsize=(6.1, 3.1), layout="constrained")
    for column, label, style in (
        ("mean_grad_norm_before_clip", "Batch mean before clipping", "o-"),
        ("max_grad_norm_before_clip", "Batch maximum before clipping", "s-"),
    ):
        axis.plot(epochs, [float(r[column]) for r in rows], style, label=label)
    axis.axhline(1, color="0.35", linestyle="--", label="Clipping threshold")
    axis.set(title=f"RSSM control reproduction, seed {rows[0]['seed']}",
             xlabel="Epoch", ylabel="Gradient norm", yscale="log", xticks=epochs)
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(frameon=False)
    save_svg(fig, output_dir / "R1_reproduction_gradient_norms.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--diagnostic-log", type=Path)
    args = parser.parse_args()
    release_inventory(args.output_dir)
    training_figure(args.output_dir)
    if args.diagnostic_log is not None:
        gradient_figure(args.output_dir, args.diagnostic_log)
