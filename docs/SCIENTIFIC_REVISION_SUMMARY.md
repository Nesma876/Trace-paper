# Scientific revision summary

## Strengthening completed

- Preserved all validated experiments, model checkpoints, primary metrics, confidence intervals, and the five original figures.
- Reframed the contribution around whether one-step predictive selection characterizes recursive physiological simulation.
- Broadened the literature comparison beyond studies using the same PhysioNet task by adding verified work on clinical calibration and physiological generative-model evaluation.
- Added a descriptive 48-hour variable-level table for HR, MAP, O2Sat, and SBP from the validated per-variable outputs. The table uses means across the five seeds and introduces no new inference.
- Clarified that the RSSM DynamicMAE difference versus Transformer is approximately 1.3%, statistically detectable, but has no demonstrated threshold of practical or clinical importance.
- Clarified that RSSM does not uniformly outperform Transformer for the four frequently measured vital signs in the new descriptive table.
- Added the long-horizon representativeness limitation: common 48-hour support contains 473 of 3,127 locked-test patients and may not represent shorter ICU stays.
- Preserved the distinction between hospital-system transportability within PhysioNet 2019 and independent external validation.
- Revised the ethics wording so it does not invent an approval, waiver, or institutional determination.
- Published the redistribution-cleared reproducibility repository at `https://github.com/Nesma876/Trace-paper`; raw records, patient-level derivatives, split assignments, and original checkpoints remain excluded.

## Provenance of the added descriptive table

Source: `release/TRACE_V4/results/internal/per_variable_temporal_metrics.csv`.

Filter: `cohort=common_48h`, `horizon=48`, models GRU/Transformer/RSSM, variables HR/MAP/O2Sat/SBP. DynamicMAE and change-variance ratio were arithmetically averaged across the five seed rows for each model-variable combination. No patient-level records were exported and no additional statistical testing was performed.

## Remaining scientific weakness

The study remains a fixed-configuration benchmarking and evaluation study rather than a new model or clinical validation. Its novelty depends on reviewers accepting the empirical disagreement among predictive fit, recursive dynamics, variability preservation, uncertainty, and observation regimes as a substantive medical-informatics result. Independent-dataset validation, stochastic trajectory evaluation, RSSM sensitivity analysis, and clinical-expert assessment remain future work.
