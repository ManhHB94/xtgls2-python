# Changelog

## 3.0.0
First Python release; the numerical results follow the Stata command `xtgls2` version 3.0.

- Estimators: `pgls` (pooled), `regls` (random effects, Swamy-Arora first step), `fegls` (fixed effects, Helmert
  transformation) and `fdgls` (first differences over calendar-adjacent periods).
- Balanced and unbalanced panels: pairwise Omega (N_ts), weights by observation pattern, Omega for `fegls` estimated by
  least squares on the moment conditions, repair of an Omega that is not positive definite (`nopdfix`, `pdfloor`),
  singleton panels dropped.
- `cov="ar1"` with lambda estimated by `ac`, `fdbc` (Baltagi-Liu) or `bl` (Baltagi-Li), or fixed (`lam`), capped by
  `lamcap`; Prais-Winsten ANOVA / weighted least squares for the variance components of `regls`.
- Iterated GLS, cluster-robust variance (any cluster variable that contains the panels), small-sample adjustments
  (`nmk`, with t and F statistics for AR(1)), analytic and probability weights.
- Stata-style variable lists with time-series operators (`L.`, `F.`, `D.`, `S.`) and factor variables (`i.`, `c.`, `#`, `##`).
- Results object with `params`, `bse`, `cov`, `conf_int()`, `wald_test()`, `predict()`, per-panel scores and a
  `summary()` in the style of statsmodels / linearmodels.
