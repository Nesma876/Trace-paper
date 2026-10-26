# TRACE IMU reviewer release

Prepared on 26 October 2026 from validated TRACE V4 artifacts and the final IMU manuscript package.

## Included

- Frozen modeling, preprocessing, and scoring configurations.
- Evaluation, reporting, training, and figure-generation code.
- Aggregate Set A and Set B tables and redistribution-cleared bootstrap arrays.
- `RESULTS_VERIFICATION.csv` with 59/59 reconciled manuscript values.
- Five vector figures and the complete 27-page IMU manuscript.
- Synthetic/unit tests and scientific audit documentation.

## Excluded

- Raw PhysioNet records.
- Patient identifiers and patient-level split assignments.
- Patient-level sufficient statistics.
- Model checkpoints and frozen-candidate binaries.
- Credentials, private workstation paths, local caches, and temporary build files.

## Known limitation

The package supports methodological inspection, aggregate-result checking, figure regeneration, and fresh retraining after authorized data acquisition. It does not support exact inference from the original trained weights because those weights are intentionally excluded.
