# Forecast representations and diagnostic scope

The historical model grid uses recursive predictive means for point scoring and prior-only recursive draws for proper scores. Each probabilistic path feeds its generated value to the subsequent window. The independent and correlated Gaussian references sample around the constant persistence center without feedback from future measurements or masks. The frozen panel selector and model score interface are in `trace.physionet2019.panel`.

Historical RSSM is retained to interpret the original benchmark. Its plug-in likelihood omits latent-mixture uncertainty and its conditional intervals undercovered. Development-only auxiliary prior CRPS improved some errors but worsened floor saturation, coverage and the 48-hour joint score. The candidate did not qualify. The results apply to that one candidate, seed and four-epoch budget.

Principled scoring confirms observed-coordinate performance under the stated representation. Clinical reliability, validity of individual prediction intervals and physiological temporal dependence require additional evidence.
