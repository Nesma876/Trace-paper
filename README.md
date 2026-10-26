# TRACE: reviewer reproducibility repository

This repository accompanies the manuscript **Beyond One-Step Accuracy: Evaluating Clinical Time-Series Models for Reliable Recursive Simulation Across Hospital Systems**, prepared for *Informatics in Medicine Unlocked*.

TRACE evaluates whether clinical time-series models selected by one-step predictive fit remain suitable for recursive simulation. It compares Linear AR, GRU, Transformer, and RSSM models across predictive fit, recursive state fidelity, temporal-change error, temporal variability, conditional interval reliability, and observation-density sensitivity.

## What reviewers can reproduce

The repository provides:

- the model and evaluation implementation;
- frozen preprocessing, state-schema, scoring, and evaluation configurations;
- aggregate internal and held-out-hospital results;
- the 59-item numerical reconciliation table;
- scripts for integrity checks and figure regeneration;
- synthetic and unit tests for implementation behavior (99 public tests plus three explicitly skipped historical-commit checks);
- the complete LaTeX manuscript and five vector figures.

Run the lightweight integrity check from the repository root:

```powershell
py -3.12 scripts/verify_public_repository.py
```

Verify the 59 reported values and included aggregate artifacts:

```powershell
py -3.12 scripts/verify_release.py
```

Regenerate the five figures from the included aggregate tables:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts/generate_figures.py
```

Linux and macOS users can replace the interpreter paths with `python3` and `.venv/bin/python`.

## Data and privacy boundary

The study uses PhysioNet/Computing in Cardiology Challenge 2019 v1.0.0 (DOI `10.13026/v64v-d857`). Obtain the records directly from PhysioNet under its terms. This repository contains no raw clinical records, patient identifiers, patient-level split assignments, or patient-level sufficient statistics.

The deterministic Set A split uses seed 4317. Expected counts and the verification hash are documented in `splits/README.md`, allowing authorized users to reconstruct the split locally without publishing patient identifiers.

## Checkpoints and exact reruns

Model checkpoints are deliberately excluded because redistribution rights have not been established. The included code and configurations support methodological inspection and fresh retraining by authorized users, while aggregate artifacts support exact checking of the reported tables and figures. The repository therefore enables transparent analytical reproduction, but it does not claim bit-for-bit reproduction of inference from the original trained weights.

## Scientific scope

The study is a fixed-configuration evaluation, not a new architecture or a clinical-deployment claim. Set B represents a second hospital system within the same PhysioNet benchmark, not an independent external dataset. No causal, counterfactual, treatment-response, or bedside validity is asserted.

## Manuscript

- `manuscript/TRACE_IMU_final.tex`: editable LaTeX source.
- `manuscript/TRACE_IMU_final.pdf`: compiled reviewer manuscript.
- `manuscript/TRACE_IMU_references.bib`: bibliography.
- `manuscript/figures/`: publication figures.

## License

The MIT license covers repository code only. PhysioNet data remain governed by their original terms. No license or redistribution claim is made for excluded model checkpoints.
