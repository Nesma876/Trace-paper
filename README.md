# TRACE

**A multi-axis evaluation of clinical trajectory models against deterministic and probabilistic baselines**

TRACE evaluates recursive clinical trajectory forecasts under partial observation. It brings together point accuracy, temporal fidelity, predictive distribution quality, and sensitivity to observation density.

## Evaluation framework

TRACE organizes evaluation around five axes:

- One-step predictive fit
- Recursive state fidelity
- Temporal fidelity
- Predictive uncertainty
- Observation-density sensitivity

Baseline strength, forecast horizon, observation support, aggregation, and hospital system shape how the results are interpreted across all five axes.

## Forecasting models

TRACE evaluates linear autoregression (AR), a gated recurrent unit (GRU), Transformer, and a recurrent state-space model (RSSM).

## Reference forecasts

TRACE compares learned forecasts with three last-observation persistence references:

- Point-mass persistence
- Marginal Gaussian persistence
- Correlated Gaussian persistence

Gaussian reference parameters are estimated exclusively from Set A development data.

## Clinical benchmark

The study uses [PhysioNet/Computing in Cardiology Challenge 2019 v1.0.0](https://doi.org/10.13026/v64v-d857). Set A uses patient-disjoint development and evaluation partitions. Set B is a held-out hospital system within the same benchmark.

Deterministic and probabilistic comparisons use explicit forecast-origin rules, observed-coordinate masks, and paired patient-level inference. Probabilistic evaluation uses 64 patients per system, one frozen origin per patient, and forecast prefixes of 4, 12, 24, and 48 hours. [Experimental design](docs/EXPERIMENTAL_DESIGN.md)

## Main findings

- The prespecified Transformer-minus-RSSM 48-hour endpoint contrast was 0.00360 (95% CI −0.04242 to 0.06224), leaving the hypothesized reversal unresolved.
- Point persistence had lower endpoint and temporal-change errors in all 16 adjusted deterministic comparisons at 48 hours.
- Adding Gaussian dispersion around the unchanged persistence center reduced 48-hour continuous ranked probability score (CRPS) by 24.7% in Set A and 25.0% in Set B.
- Across the 16 adjusted 48-hour comparisons against Gaussian persistence, five favored persistence, eleven were unresolved, and none favored a learned forecast. Some exploratory four-hour comparisons favored GRU or Transformer.

## Reproducibility

The repository provides the scientific implementation, configurations, aggregate evaluation results, statistical procedures, supplementary aggregate tables, and figure-generation scripts.

From the repository root in a Python 3.12 environment with a platform-appropriate PyTorch build:

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/verify_aggregates.py
python scripts/verify_persistence_aggregates.py
python scripts/generate_figures.py
python scripts/generate_persistence_exhibits.py exhibit_output results/probabilistic_persistence
```

These commands verify the released code and aggregate evidence. Exact historical replay requires separately authorized data and artifacts. [Reproduction guide](docs/REPRODUCIBILITY.md) · [Supplementary file inventory](supplementary/file_inventory.csv) · [Limitations](docs/LIMITATIONS.md)

## Authors, citation, and license

Nesma Settouti, Souaad Hamza-Cherif, and Mohammed El Amine Bechar.

Cite the software using [CITATION.cff](CITATION.cff) and cite PhysioNet separately. The code is distributed under the [MIT License](LICENSE).
