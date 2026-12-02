# TRACE

**Beyond Endpoint Accuracy: Evaluating Levels, Temporal Changes, and Uncertainty in Partially Observed Clinical Trajectories**

Implementation of TRACE, a multidimensional evaluation protocol for clinical trajectory forecasting under partial observation.

- **Temporal scale** — Endpoint and prefix level errors, and observed increment errors at distinct lags.
- **Aggregation estimands** — Variable-macro, patient-balanced and observation-weighted error.
- **Predictive uncertainty** — Marginal probabilistic scores, empirical coverage and sharpness, and trajectory-summary diagnostics where a joint distribution is available.

Compare qualified deterministic and probabilistic references on matched observed support. Pair contrasts by patient, state the cross-system evaluation design, and identify descriptive, pointwise and adjusted evidence separately.

## Verify the software

With Python 3.12:

```sh
python -m venv .venv
# Activate the environment for your platform.
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/synthetic_evaluation.py
```

The example is synthetic. The commands require no clinical data or checkpoints. See [evaluation and reproducibility](docs/reproducibility.md) for the scope of the clinical workflows and the aggregate interface.

Code license: [MIT](LICENSE).
