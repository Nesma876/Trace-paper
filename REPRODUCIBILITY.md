# Reproducibility workflow

## 1. Environment and integrity

Use Python 3.12 from a clean checkout. Install `requirements-lock.txt`, then run:

```powershell
py -3.12 scripts/verify_public_repository.py
py -3.12 scripts/verify_release.py
```

The first command checks the publication boundary. The second checks the 59-item numerical reconciliation, required configurations, and the five non-empty vector figures.

## 2. Dataset acquisition

Obtain PhysioNet/Computing in Cardiology Challenge 2019 version 1.0.0 from the official source under its terms (DOI `10.13026/v64v-d857`). Raw records are not redistributed.

```powershell
.\.venv\Scripts\python.exe scripts/physionet2019/download.py
.\.venv\Scripts\python.exe scripts/physionet2019/inventory.py
.\.venv\Scripts\python.exe scripts/physionet2019/prepare.py
.\.venv\Scripts\python.exe scripts/physionet2019/audit.py
```

Expected inventory: Set A 20,336 patients and 790,215 rows; Set B 20,000 patients and 761,995 rows. The deterministic Set A split uses seed 4317, with 14,198 training, 3,011 validation, and 3,127 internal-test patients. See `splits/README.md` for the canonical split hash.

## 3. Frozen method

Use the `FROZEN_*.yaml` files, `INTERNAL_MODELLING.json`, and Set A training statistics. Normalization and imputation are fitted on Set A training only. `SepsisLabel` is not a model input, forecast target, or selection metric. Generated recursive states receive mask zero and never ingest future values or masks.

## 4. Evaluation and statistics

The implementation is under `src/` and `scripts/source/`. Evaluation uses observed endpoints, training-standard-deviation normalization, equal variable macro weighting, and common 48-hour support for primary comparisons. DynamicMAE uses consecutive genuinely observed future pairs and excludes the origin-to-first-prediction transition.

Included aggregate tables reproduce the reported values. Bootstrap replicate arrays are included, but patient-level sufficient statistics are not. Authorized full recomputation requires reconstructing them from independently obtained PhysioNet records.

## 5. Checkpoints

Original checkpoints are not redistributed. Fresh retraining is supported by the code and configurations, but exact inference from the original weights is not available from this public package. This limitation is deliberate and must not be interpreted as full bit-for-bit reproducibility.

## 6. Figures

Regenerate the five figures from aggregate tables without model inference:

```powershell
.\.venv\Scripts\python.exe scripts/generate_figures.py
```

## 7. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest --basetemp=.pytest-runtime -q
```

The private-source audit passed 102/102 synthetic/unit tests. In the clean public history, 99 tests pass and three historical-commit equivalence checks are skipped because their baseline commit is intentionally not published. These tests validate implementation behavior; they do not independently reproduce the clinical experiment.

## 8. Manuscript build

From `manuscript/`, run `pdflatex TRACE_IMU_final.tex`, `bibtex TRACE_IMU_final`, followed by two further `pdflatex` passes. The distributed PDF has 27 pages and contains the five figures, declarations, and resolved references.
