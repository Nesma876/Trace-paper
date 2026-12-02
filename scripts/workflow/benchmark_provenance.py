"""Create or verify a frozen design without opening held-out records."""
import argparse
import csv
import json
from pathlib import Path

import yaml

from audit_release import HERE, ROOT
from r3_long import SEEDS, HOURS
from trace.physionet2019.pipeline import sha
from validate_frozen_rssm import verified_data_root

MODELS=("linear_ar","gru","transformer","rssm")


def build(private):
    data,stats=verified_data_root(private)
    source=private/"outputs/v4_internal/frozen_seed_checkpoint_manifest.json"
    records=json.loads(source.read_text())
    if {(r["model"],r["seed"]) for r in records}!={(m,s) for m in MODELS for s in SEEDS} or len(records)!=20:
        raise ValueError("Unexpected frozen checkpoint grid")
    checkpoints=[]
    for row in records:
        path=Path(row["checkpoint"])
        if sha(private/"checkpoints/v4_internal"/path)!=row["checkpoint_hash"]:
            raise ValueError("Checkpoint digest mismatch")
        checkpoints.append(dict(model=row["model"],seed=row["seed"],path=path.as_posix(),
                                sha256=row["checkpoint_hash"],training_config_sha256=row["config_hash"]))
    protocols=(
        "R2_frozen_evaluation_config.yaml","R3_frozen_mc_protocol.md","R3_metric_definitions.md",
        "R3_trajectory_selection_protocol.md","R4_sensitivity_protocol.yaml","R4_estimand_definitions.md",
        "R5_reporting_protocol.yaml","R5_variable_dictionary.csv","R2_R5_statistical_audit.md",
        "R3_metric_stability_matrix.csv","r2_persistence.py","r3_long.py","r4_r5_validation.py",
        "r1ter_downstream.py","r1ter_robustness.py","locked_evaluation_readiness.md",
    )
    frozen=[p for p in (ROOT/"configs/physionet2019").glob("*") if p.is_file()]+[HERE/p for p in protocols]
    frozen += [HERE.parent/"physionet2019"/p for p in
               ("internal.py","internal_evaluation.py","external_evaluation.py","internal_reporting.py")]
    with (HERE/"R3_metric_stability_matrix.csv").open(newline="",encoding="utf-8") as f:
        stability=list(csv.DictReader(f))
    gate=[dict(model=r["model"],hours=int(r["horizon"]),metric=r["metric"],
               seeds_passed=int(r["seeds_passed"]),seeds_evaluated=int(r["seeds_evaluated"]),
               budget=int(r["budget"]) if r["decision"]=="GO" else None,development_decision=r["decision"])
          for r in stability]
    common=[]
    for h in HOURS:
        for metric in sorted({r["metric"] for r in gate}):
            rows=[r for r in gate if (r["hours"],r["metric"])==(h,metric)]
            common.append(dict(hours=h,metric=metric,all_four_pass=len(rows)==4 and
                               all(r["development_decision"]=="GO" for r in rows)))
    with (data/"splits/setA_patient_split.csv").open(newline="",encoding="utf-8") as f:
        counts={}
        for row in csv.DictReader(f):
            counts[row["split"]]=counts.get(row["split"],0)+1
    return dict(status="frozen_design_no_held_out_execution",base_revision="df543a5",authorization=False,
        evaluation_class="post_review_robustness_with_known_historical_outcomes",
        original_endpoint="normalized common-48h recursive state MacroMAE, Transformer minus RSSM",
        original_hypothesis="model-selection reversal from one-step validation to common-48h state fidelity",
        seeds=list(SEEDS),checkpoints=checkpoints,checkpoint_manifest_sha256=sha(source),
        set_a=dict(split_manifest_sha256=stats["split_hash"],counts=counts,
                   frozen_training_scaler_sha256=sha(data/"audit/frozen_training_stats.json")),
        set_b=dict(role="held-out hospital-system transportability",patients_historical=20000,
                   intake_mask_receipt_sha256=sha(ROOT/"statistics/external/external_ground_truth_signature.json")),
        horizons=[1,4,12,24,48],
        origins=dict(history_hours=4,minimum_future_hours=4,stride=1,common_followup_hours=48,no_cross_patient=True),
        masks=dict(observed_only=True,generated_observed_flag=0,target_mask_scoring_only=True),
        inference=dict(deterministic="recursive prior means and last-observed persistence",
                       persistence_fallback="frozen Set A training mean",
                       stochastic="actual Gaussian or RSSM reset prior-path mixture",
                       rssm_training="permanent STOP",calibration="frozen historical"),
        support=dict(state_cells=100,dynamic_pairs=100,common_horizons=list(HOURS),
                     fixed_required_support_within_pair=True,sensitivity_thresholds=[50,100,200]),
        stochastic=dict(streams=[4317,4973,5501,6211],max_draws=200,
                        origins="separate post-review one uniform common-48 origin per eligible patient, seed 4317",
                        metric_gates=gate,common_four_model_gate=common,
                        unsupported=["latent-marginal NLL","joint latent NLL","persistence probabilistic score",
                                     "individual prediction intervals"]),
        bootstrap=dict(attempted=2000,rng=4317,unit="patient clusters and paired training-seed positions",
                       zero_support="exclude undefined entire contrast and report count and reason",
                       intervals="pointwise exploratory for post-review analyses"),
        native_variables=["HR","MAP","Resp","O2Sat","Temp","Lactate","Creatinine"],
        sensitivity=["horizon-specific","fixed common-48","patient-balanced","observation-weighted","support threshold"],
        examples=dict(seed=4317,selection="pre-prediction random/density/variability by origin context",
                      storage="authorized private research root"),
        expected_outputs=["integrity and compute receipts","paired deterministic and persistence tables",
                          "metric-gated stochastic tables","cohort flow and characteristics",
                          "native-unit paired intervals","private example figures"],
        compute=dict(development_device="four-thread CPU",batching="required for held-out forecasts",
                     locked_compute="benchmark the separate deterministic and gated stochastic workloads in preflight"),
        protocol_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(frozen)})


def governed_manifest(private,verify):
    manifest=HERE/"locked_evaluation_manifest.yaml"
    sidecar=HERE/"locked_evaluation_manifest.sha256"
    result=build(private)
    if verify:
        if yaml.safe_load(manifest.read_text(encoding="utf-8"))!=result:
            raise ValueError("Manifest differs from frozen inputs")
        if sidecar.read_text(encoding="utf-8").split()!=[sha(manifest),manifest.name]:
            raise ValueError("Manifest checksum mismatch")
    else:
        with manifest.open("x",encoding="utf-8",newline="\n") as f:
            yaml.safe_dump(result,f,sort_keys=False)
        with sidecar.open("x",encoding="utf-8",newline="\n") as f:
            print(sha(manifest),"",manifest.name,file=f)
    print("Frozen checkpoint and protocol provenance verified without held-out inference.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    governed_manifest(args.private_root.resolve(),args.verify)
