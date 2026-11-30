# TRACE: A multi-axis evaluation of clinical trajectory models against deterministic and probabilistic baselines

Nesma Settouti, Souaad Hamza-Cherif, and Mohammed El Amine Bechar

TRACE evaluates recursive clinical trajectory forecasts under partial observation. It compares learned forecasts with deterministic and Gaussian persistence on matched forecast origins and observed coordinates.

## Scientific motivation and evaluation framework

Low point error can coexist with suppressed temporal variation. An unchanged forecast center can also earn a better probabilistic score when it represents plausible deviations. TRACE keeps five axes separate: one-step predictive fit, recursive endpoint fidelity, temporal fidelity, conditional uncertainty, and observation-density sensitivity. Reference strength, horizon, cohort, aggregation and hospital system affect interpretation across the profile.

## Supported models and reference forecasts

The learned grid comprises linear autoregression (AR), a gated recurrent unit (GRU), Transformer and the historical recurrent state-space model (RSSM). Learned forecasts use recursive means or sampled paths. The reference center is last-observation persistence with a training-mean fallback. It supports a point mass, independent marginal Gaussian coordinates, and a correlated Gaussian distribution with a regularized separable correlation. Dispersion and correlations are estimated from Set A development data.

## Dataset and experimental design

The study uses [PhysioNet Challenge 2019 v1.0.0](https://doi.org/10.13026/v64v-d857). Set A has patient-disjoint training, validation and internal evaluation partitions. Set B is a second hospital system in the same benchmark. Common-48 deterministic comparisons use all eligible origins in 473 Set A and 2,986 Set B patients. Stochastic scoring reuses one frozen origin per patient for 64 patients per system. Each of four independent streams has 200 paths with prefixes at 4, 12, 24 and 48 hours. The original reversal test was prespecified. Exploratory protocols were specified before execution after the initial outcomes were known. [Experimental design](docs/EXPERIMENTAL_DESIGN.md)

## Evaluation metrics

One-step fit uses normalized MacroMAE and Gaussian plug-in NLL. Point rollouts use endpoint State MacroMAE, DynamicMAE, first-difference variance ratios, conditional coverage, and matched prefix MAE and patient-averaged masked trajectory RMSE. Distributional evaluation uses observed-cell CRPS and masked Energy Score with dimension normalization. Patient and applicable training-seed labels are paired. Reported contrasts distinguish pointwise intervals and separate 16-comparison Bonferroni families. [Metrics](docs/METRICS.md) · [Inference](docs/STATISTICAL_ANALYSIS.md)

## Main scientific findings

- The original Transformer-minus-RSSM 48-hour endpoint contrast was 0.00360 (95% CI [−0.04242, 0.06224]). The hypothesized reversal remains unresolved.
- Point persistence produces zero temporal change and was favored in all 16 adjusted deterministic endpoint and change-error comparisons. The Set A equal-patient Transformer comparison was unresolved. Set A MAP error was 11.62 mm Hg for Transformer and 12.82 mm Hg for persistence on matched endpoints.
- On the stochastic panels, the Gaussian marginal 48-hour CRPS was 0.5726 in Set A and 0.6078 in Set B, reductions of 24.7% and 25.0% from the point mass with the same center. Correlated Gaussian masked Energy Score was 0.7343 and 0.8056.
- At 48 hours, five adjusted proper-score contrasts favored probabilistic persistence, eleven were unresolved, and none favored learned distributions. The historical 48 pointwise advantages of GRU, Transformer and RSSM used the point mass as reference. Some exploratory four-hour comparisons favor GRU or Transformer against stronger references.
- The historical RSSM supports diagnostic interpretation. A single development candidate failed qualification and is outside the held-out model grid.

## Repository structure

| Path | Content |
| --- | --- |
| `src/trace/` | Models, data preparation, forecast and scoring kernels |
| `configs/` | Scientific protocols and model settings |
| `scripts/` | Data access, analysis entry points, aggregate checks and exhibits |
| `results/` | Aggregate scores, uncertainty, support, sensitivity and diagnostics |
| `figures/` | Vector scientific figures |
| `supplementary/` | Machine-readable evidence inventory |
| `tests/` | Public-safe regression fixtures |
| `docs/` | Methods, interpretation and reproducibility |

## Installation and lightweight verification

Use Python 3.12 and a platform-appropriate PyTorch build. The direct versions are in [requirements-lock.txt](requirements-lock.txt).

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/verify_aggregates.py
python scripts/verify_persistence_aggregates.py
```

## Reproducing analyses, figures and tables

The [reproduction guide](docs/REPRODUCIBILITY.md) identifies the data preparation and historical training and evaluation entry points. The [reference forecast protocol](docs/PROBABILISTIC_PERSISTENCE.md) documents development-array fitting, frozen ensemble scoring, pairing and inference. Exact historical replay requires separately authorized data, checkpoints and panel artifacts.

```sh
python scripts/generate_figures.py
python scripts/generate_persistence_exhibits.py exhibit_output results/probabilistic_persistence
```

## Supplementary results and limitations

The [supplementary inventory](supplementary/file_inventory.csv) identifies the aggregate and visual evidence. Scores apply to the observed supports, evaluated horizons and selected configurations. The 64-patient panels limit precision. Unresolved differences do not establish equivalence, and joint score differences do not establish physiological dynamics or clinical usefulness. Set B remains within the source benchmark. [Limitations](docs/LIMITATIONS.md)

## Data availability, citation and license

Obtain source records directly from [PhysioNet](https://physionet.org/content/challenge-2019/1.0.0/) under the dataset's terms. The repository contains aggregate results and code. Cite the software using [CITATION.cff](CITATION.cff) and the dataset separately. The code uses the [MIT License](LICENSE).
