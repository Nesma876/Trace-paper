# TRACE: A Multi-Axis Evaluation of Temporal Fidelity and Predictive Uncertainty in Clinical Trajectory Models

TRACE evaluates clinical time-series forecasts under partial observation. It aligns forecast origins, observed targets, and patient-level inference so that point accuracy, change errors, variability, and probabilistic scores can be interpreted on their own terms.

## Framework and study

The five evaluation axes are one-step predictive fit, recursive endpoint fidelity, temporal fidelity, conditional uncertainty, and observation-density sensitivity. Patient eligibility, observation counts, weighting, and hospital system define the scope of each comparison. Forecasts use linear AR, GRU, Transformer, RSSM, and persistence. Learned models support recursive predictive means and sampled paths. Persistence also supplies an exploratory point-mass distribution.

The study uses [PhysioNet Challenge 2019 v1.0.0](https://doi.org/10.13026/v64v-d857). Set A contains patient-disjoint training, validation and evaluation records. Set B is a held-out hospital system of the same dataset. Common-48 deterministic comparisons use all eligible forecast origins. Stochastic comparisons use one origin per patient from separate 64-patient panels and evaluate prefixes at 4, 12, 24 and 48 hours. See [design](docs/EXPERIMENTAL_DESIGN.md) and [metrics](docs/METRICS.md).

## Main findings

- The prespecified Transformer-minus-RSSM 48-hour endpoint contrast was 0.00360, with 95% CI [−0.04242, 0.06224]. The hypothesized reversal remains unresolved.
- Persistence had lower 48-hour endpoint State MacroMAE and rollout DynamicMAE in all 16 Bonferroni-adjusted matched contrasts, while predicting zero temporal variation.
- GRU, Transformer, and RSSM improved CRPS and masked Energy Score over exploratory point-mass persistence at all four horizons in both reduced panels. These 48 intervals are pointwise and use different support from the deterministic comparisons.
- Equal patient weighting gave a small, unresolved Set A Transformer contrast. For Set A MAP, persistence MAE was 12.82 mm Hg and Transformer MAE was 11.62 mm Hg on matched observed endpoints. Thus the macro-average result does not extend to every variable.
- The directions replicated on the named supports in the two hospital systems. Broader Set B horizon-specific learned pairings, locked calibration, and clinical utility remain unestablished.

## Repository and quick start

- `src/trace/` contains models, preprocessing and evaluation kernels.
- `configs/` contains the frozen scientific specifications.
- `scripts/` contains data-access entry points and aggregate verification.
- `results/` and `figures/` contain downloadable aggregate evidence and vector figures.
- `docs/` and `splits/` document reproducibility and restrictions.

From the repository root in a Python 3.12 environment:

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/verify_aggregates.py
python scripts/generate_figures.py
```

These commands use synthetic tests and aggregate artifacts. Use the [reproduction guide](docs/REPRODUCIBILITY.md) for authorized data reconstruction and exact-checkpoint scope. Individual data, split memberships, forecasts, and checkpoints are excluded. The scientific methods are documented in this repository.

## Citation and license

Cite the TRACE software using [CITATION.cff](CITATION.cff) and cite the PhysioNet resource separately under its terms. The software uses the [MIT License](LICENSE).
