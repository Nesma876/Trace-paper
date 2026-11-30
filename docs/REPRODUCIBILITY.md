# Reproduction levels

## 1. Lightweight verification

Run the commands in the root README. The tests and score figures can run without patient data or checkpoints. `scripts/verify_aggregates.py` checks the released estimands and manuscript headline values against the aggregate tables. Hash verification detects changes to released inputs.

## 2. Independent experimental reconstruction

For separately authorized reproduction, study the source of these entry points. From a Git checkout with permitted PhysioNet access, prepare the original file inventory, deterministic patient split and train-only scaler:

```sh
python scripts/physionet2019/download.py
python scripts/physionet2019/inventory.py
python scripts/physionet2019/prepare.py
python scripts/physionet2019/premodelling_audit.py
python scripts/physionet2019/audit.py
```

The original entry points for training, internal evaluation and external evaluation are `train.py`, `evaluate_internal.py`, `report_internal.py` and `evaluate_external.py` in the same directory. Run `--help` before using them in a separately authorized research environment. The external entry point requires the documented unlock flag and is fail-closed after its logged event. The additional forecast and scoring kernels are in `forecasting.py`, `paired_metrics.py` and `proper_scores.py`. They expose array-level interfaces. Aggregate CSV verification is distinct from orchestration of all these stages.

## 3. Exact checkpoint inference

Exact historical forward passes require the original model binaries and applicable data authorization. Some deterministic analyses were reconstructed from protected historical sufficient statistics. Neither the checkpoints nor those statistics are shipped. Retraining may differ from the historical runs even with identical configs and seeds. See [design](EXPERIMENTAL_DESIGN.md) for the frozen semantics.
