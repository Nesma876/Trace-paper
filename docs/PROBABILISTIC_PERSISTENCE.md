# Probabilistic persistence extension

The original results remain in their historical directories. The exploratory stronger-reference extension reuses the original one-origin, 64-patient common-48 panels and the original finite 200-path ensemble score. The absolute differences, Monte Carlo precision, paired intervals and support counts are in results/probabilistic_persistence. The principal family consists of four models, two systems and two scores at 48 hours. Positive contrasts favor persistence.

## Reproduce the public aggregates and exhibits

Install the pinned scientific dependencies and pytest, then run from the repository root.

```text
python scripts/verify_aggregates.py
python scripts/verify_persistence_aggregates.py
python -m pytest -q
python scripts/generate_persistence_exhibits.py exhibit_output results/probabilistic_persistence
```

The figure command creates tables and two vector figures. No patient arrays are needed.

## Fit and score with authorized local arrays

Apply the frozen preprocessing in the experimental design documentation. For each eligible origin, causally carry the last observed value for each variable, with zero on the normalized scale when no value has been observed. Use the one-origin rule and seed in the configuration. Use only training patient residuals for scale and correlation fitting, even-indexed sorted validation patients for scale calibration and odd-indexed validation patients for qualification. Split validation patients before applying eligibility. Build aligned arrays shaped patient by lead by variable, with Boolean masks. The source of every observed residual is the normalized future value minus that patient's persistence center. Neither future masks nor outcomes are inputs to sampling.

Call `fit_development_reference` in `trace.physionet2019.probabilistic_persistence` with disjoint training and calibration arrays. Compare the calibrated and unscaled Gaussian on qualification CRPS, then compare the correlated and independent reference on qualification Energy Score. Check 100–200 draw changes and between-stream SE using the configured streams. The released multiplier is 1 and the joint covariance is the separable correlation scaled by the coordinate standard deviations. The independent baseline leaves both factors unset.

Apply `proper_scores.score` to sampled prefix paths and common observed masks. Use `matched_score_support` for score decomposition, matched recursive deterministic metrics and paired bootstrap. Patient-level sufficient statistics, archived model predictions and model checkpoints remain in controlled storage. The released package supports aggregate checks and reproduces figures; exact patient-level replay requires authorized inputs.
