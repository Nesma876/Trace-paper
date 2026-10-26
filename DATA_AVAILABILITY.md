# Data availability and privacy boundary

TRACE uses the PhysioNet/Computing in Cardiology Challenge 2019 dataset, version 1.0.0, DOI `10.13026/v64v-d857`.

Researchers must obtain the source records directly from PhysioNet and comply with its access and use conditions. This public repository does not redistribute:

- raw or derived patient-level records;
- patient identifiers or source filenames tied to individuals;
- patient-level train, validation, or test assignments;
- patient-level sufficient statistics;
- credentials, access tokens, or private workstation paths.

The Set A split is reconstructed deterministically with seed 4317. Expected cohort counts and the canonical split hash are recorded in `splits/README.md`.
