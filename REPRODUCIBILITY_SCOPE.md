# Reproducibility scope

## Included

- Frozen methods and configuration files.
- Evaluation and reporting source code.
- Aggregate result tables and bootstrap replicate arrays cleared for redistribution.
- A 59-item manuscript-to-artifact reconciliation table.
- Figure-generation code and five vector figures.
- Synthetic and unit tests that assess implementation behavior.
- The complete IMU manuscript source, bibliography, and compiled PDF.

## Excluded

- Raw PhysioNet records and all patient-level derivatives.
- Patient-level split assignments.
- Original model checkpoints and frozen-candidate binaries.
- Local execution receipts containing private workstation paths.
- Temporary rendering, compiler, cache, and editor files.

## Interpretation

The package supports inspection of the complete approach, verification of reported aggregate values, regeneration of figures, and fresh execution by researchers who obtain the data independently. Because the original weights are excluded, it does not claim bit-for-bit inference reproduction from those weights. The synthetic/unit test suite verifies software behavior and is not an independent replication of the clinical experiment.
