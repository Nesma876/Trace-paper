# Reproducibility

The README commands validate the package on synthetic inputs. They require no protected data. The three historical default-model regression cases compare exact tensors and predictions to Git object 5e3ba3da011e5c478651c440b0e35e2fc8cd6c4e. That object is not included in the release history. Pytest reports these cases as skipped if the reference object is unavailable.

## Render figures

From the repository root, run:

    python scripts/workflow/generate_figures.py --aggregates PATH --benchmark PATH --output PATH

The aggregate directory contains the prefix and lag results, directâ€“recursive temporal contrasts, weighted contrasts, direct Gaussian marginals, paired CRPS and analytic projections. The benchmark directory contains common-48 absolute scores and contrasts, and the expanded GRU and Gaussian reference scores. Each CSV must retain its archived schema, numeric precision, system labels and comparison metadata. Missing inputs raise a file error. The output directory contains the two schematic figures and six empirical main panels, plus selected supporting figures. The protocol schematic is an editorial reconstruction of the published design.

## Assessments with authorized clinical inputs

The scripts under scripts/workflow retain the scientific computations and historical conventions. Use explicit local directories:

| Environment variable | Inputs or output |
| --- | --- |
| TRACE_REPLAY_ROOT | Historical replay archive root with its data, partition and provenance layout |
| TRACE_BENCHMARK_DIR | Benchmark CSV directory with Gaussian parameter and factor files in its parent |
| TRACE_RECEIPTS_DIR | Frozen contracts and privately held model checkpoints |
| TRACE_CACHE_DIR | Existing patient-local sufficient statistics |
| TRACE_OUTPUT_DIR | Existing authorized destination for outputs |
| TRACE_AUTHORIZED_OUTPUT_ROOT | Authorized Windows storage root for CLI operations that verify NTFS ACLs |

Run the following scripts with Python from the repository root:

- evaluate_probability.py recomputes direct Gaussian CRPS, coverage, width and analytic Gaussian projections using the frozen models and reference receipt.
- evaluate_projections.py uses the frozen stochastic GRU models and stream seeds.
- evaluate_multiscale.py and compare_systems.py analyze the common-48 evaluation support. evaluate_native_units.py uses the cached sufficient statistics. evaluate_observation_regimes.py uses frozen development thresholds and matched observed endpoints.
- audit_inputs.py accepts aggregate or raw. build_supplement.py reads existing CSV inputs and writes the derived supplement tables and figures.
- train_aligned.py, prepare_training.py, evaluate_common48.py and evaluate_strong_baselines.py expose their arguments with --help. The Windows preflight checks explicit authorization, destination, disk capacity and allowed ACLs. The archived training manifests also bind original code fingerprints.
- Run `python scripts/workflow/export_stochastic_scores.py RECEIPTS OUTPUT` to export the historical stochastic GRU scores from archived receipts. The expanded 300-patient descriptors preserve the separate seed and simulation-stream summaries. They leave the 64-patient benchmark inference and its comparison families unchanged.
- For horizon-specific eligibility, run `python scripts/workflow/evaluate_horizon_direct.py --help` and `python scripts/workflow/evaluate_horizon_references.py --help`. These commands use the archived 12-, 24- and 48-hour eligibility flows, observed masks and original support thresholds. Common-48 uses `evaluate_common48.py`. Use a separate authorized output location for a replay and supply the matching immutable receipts. Archived run receipts bind original script hashes. The ported sources cannot resume an original run under a different hash.
- evaluate_gaussian_references.py, evaluate_stochastic_gru.py and evaluate_stochastic_projections.py retain the historical stochastic workflows and report their CLI arguments with --help.

Figure rendering from aggregates, recomputation from cached patient statistics, frozen checkpoint inference and retraining use different inputs. The research data, forecasts, checkpoints, receipts containing private information and restricted aggregate CSVs are external to this repository. Historical replay requires the matching archived inputs and provenance. The repository does not establish a mechanism for obtaining those inputs.
