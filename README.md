# xtgls2 (Python)

General GLS estimators for **large-N, fixed-T panel data**, following Kiefer (1980) and Wooldridge (2002, 2010):
pooled GLS, random-effects GLS, fixed-effects GLS (Helmert transformation) and first-difference GLS, with an
unstructured or an AR(1) error covariance matrix, for **balanced and unbalanced** panels.

This package is a Python port of the Stata command [`xtgls2`](https://github.com/ManhHB94/xtgls2) (version 3.0)
and reproduces its numerical results; it is not an official Stata or Python command.

## Features

| | |
|---|---|
| Estimators | `pgls` (pooled), `regls` (random effects), `fegls` (fixed effects), `fdgls` (first differences) |
| Panels | balanced or unbalanced (pairwise Omega, weights by observation pattern), gaps in the calendar |
| Error covariance | unstructured (default) or `cov="ar1"` with lambda by `ac`, `fdbc` (Baltagi–Liu), `bl` (Baltagi–Li) or fixed |
| Iteration | two-step FGLS or iterated GLS (`igls=True`), log likelihood for balanced unstructured fits |
| Standard errors | ordinary, cluster-robust (by panel or by any variable that contains the panels), `nmk` small-sample adjustments (t and F with AR(1)) |
| Weights | analytic (`aweight`) and probability (`pweight`) weights |
| Variable lists | Stata style: `x1 L.x2 D.x3 i.year c.x1#c.x2 ...` |
| Other | repair of an Omega that is not positive definite, singleton panels dropped, collinear regressors dropped, predictions, per-panel scores, Wald tests |

## Installation

From GitHub (needs `git`):

```bash
pip install git+https://github.com/ManhHB94/xtgls2-python.git
```

Or clone the repository and install it in editable mode:

```bash
git clone https://github.com/ManhHB94/xtgls2-python.git
cd xtgls2-python
pip install -e ".[test]"
pytest
```

Requires Python ≥ 3.9, NumPy, pandas and SciPy.

## Quick start

```python
import pandas as pd
import xtgls2
import requests
import pandas as pd

url = "https://www.stata-press.com/data/r19/abdata.dta"
file_path = "abdata.dta"

# Download the Stata dataset
response = requests.get(url, timeout=60)
response.raise_for_status()

with open(file_path, "wb") as f:
    f.write(response.content)

# Read the Stata dataset
data = pd.read_stata(file_path)  # Arellano-Bond data
#df = pd.read_stata("https://www.stata-press.com/data/r18/abdata.dta")      # Arellano-Bond data

# Stata:  xtgls2 n k w ys, fegls robust
res = xtgls2.xtgls2("n k w ys", data=df, ivar="id", tvar="year", model="fegls", robust=True)
print(res.summary())

res.params        # coefficients (pandas Series)
res.bse           # standard errors
res.cov           # covariance matrix of the estimators
res.conf_int()    # confidence intervals
res.wald_test(["k", "w"])
res.predict()     # linear prediction (residuals: kind="residuals")
```

Formula strings and the class interface are also available:

```python
xtgls2.xtgls2("n ~ k + w + ys", data=df, ivar="id", tvar="year", model="regls")

model = xtgls2.XTGLS2(df, "n", "L.n k w ys i.year", ivar="id", tvar="year",
                      model="regls", cov="ar1", igls=True, cluster="id")
res = model.fit()
res.lam, res.sigma_e, res.sigma_u        # AR(1) parameters
```

Example output (simulated unbalanced panel):

```
                          XTGLS2 Estimation Summary
==============================================================================
Dep. variable:                           y   R-squared (within):        0.6772
Estimator:              General GLS (PGLS)   R-squared (between):       0.6558
Error covariance:             Unstructured   R-squared (overall):       0.5472
No. observations:                     2162   Wald chi2(2):            5833.507
No. groups:                            300   Prob > chi2:               0.0000
Time periods:                            8
Obs per group (min/avg/max):               4/7.2/8
Covariance:       Robust, clustered by id (300 clusters)

                             Parameter Estimates
==============================================================================
                    coef   std err        z    P>|z|     [0.025    0.975]
------------------------------------------------------------------------------
k                 0.7294    0.0108    67.51    0.000     0.7082    0.7506
w                -0.3925    0.0108   -36.39    0.000    -0.4137   -0.3714
const             0.8919    0.0551    16.20    0.000     0.7840    0.9998
==============================================================================
```

## Stata option → Python argument

| Stata | Python |
|---|---|
| `pgls` / `ols`, `re`, `fe`, `fd` | `model="pgls"`, `"regls"`, `"fegls"`, `"fdgls"` (the Stata abbreviations are accepted) |
| `noconstant` | `noconstant=True` (always for `fegls`, `fdgls`) |
| `igls`, `iterate(#)`, `tolerance(#)` | `igls=True`, `iterate=`, `tolerance=` |
| `robust`, `cluster(var)` | `robust=True`, `cluster="var"` |
| `nmk` | `nmk=True` |
| `[aweight=w]`, `[pweight=w]` | `aweight="w"`, `pweight="w"` |
| `cov(ar1)` | `cov="ar1"` |
| `lamest(ac\|fdbc\|bl)` | `lamest="ac"` / `"fdbc"` / `"bl"` |
| `lambda(#)`, `lamcap(#)` | `lam=`, `lamcap=` |
| `nopdfix`, `pdfloor(#)` | `nopdfix=True`, `pdfloor=` |
| `level(#)` | `level=0.95` (a fraction) |
| `if` | `subset=` (boolean array or `DataFrame.query` string) |
| `xtset ... , delta(#)` | `tdelta=` (spacing of the time variable) |
| `predict, xb / residuals` | `res.predict(kind="xb")`, `res.predict(kind="residuals")` |
| `predict, scores` | `res.unit_scores` (one row per panel) |

Differences from Stata: the constant is the **last** coefficient and is called `const`; `lambda` is `lam`
(a Python keyword); a datetime time variable needs `time_freq` (`"Y"`, `"Q"`, `"M"`, ...); `margins` is not implemented.
In interactions an unprefixed variable is a factor variable, as in Stata (use `c.x` for a continuous one).

## Methods (summary)

For panel *i*, `y0_i = T_i y_i`, `X0_i = T_i X_i` with `T_i = I` (pgls, regls), the Helmert matrix of order `T_i`
(fegls) or the first-difference matrix over calendar-adjacent periods (fdgls), and

```
beta = (sum_i X0_i' inv(Omega_i) X0_i)^-1 (sum_i X0_i' inv(Omega_i) y0_i)
Var  = (sum_i X0_i' inv(Omega_i) X0_i)^-1                                         (ordinary)
Var  = c (sum X0'inv(Omega)X0)^-1 (sum_g s_g s_g') (sum X0'inv(Omega)X0)^-1       (cluster-robust)
```

`Omega_i = S_i Omega S_i'`; Omega is a *T x T* matrix (T = number of distinct time values), estimated from first-step
residuals by `Omega[t,s] = sum_i s_it s_is u_it u_is / N_ts` (balanced panels: `N^-1 sum u_i u_i'`), or, with `cov="ar1"`,
`Omega = sigma^2 Lambda`, `Lambda[t,s] = lambda^{|t-s|}`. First steps: pooled OLS (pgls), Swamy–Arora random effects
(regls), within / first-difference OLS (fegls, fdgls). See the docstrings of `xtgls2.XTGLS2` and the Stata help file for details.

## Validation

* `tests/test_reference.py` compares the vectorised engine with (a) an independent per-panel implementation of the
  unstructured estimators and (b) a port of `xtgls2.mata` for the AR(1) models, on balanced, unbalanced and gapped panels
  (differences ≈ 1e-14).
* `tests/test_properties.py` checks theoretical properties (e.g. FEGLS = FDGLS with AR(1) errors when there are no gaps).
* `tests/test_stata_reference.py` compares with Stata's output on the Arellano–Bond data. Set
  `XTGLS2_ABDATA=/path/to/abdata.dta` and run `pytest tests/test_stata_reference.py -s`.

## References

* Kiefer, N. M. (1980). Estimation of fixed effect models for time series of cross-sections with arbitrary intertemporal
  covariance. *Journal of Econometrics*, 14(2), 195–202.
* Wooldridge, J. M. (2002, 2010). *Econometric Analysis of Cross Section and Panel Data*. MIT Press.
* Baltagi, B. H. and Li, Q. (1997) and Baltagi, B. H. and Liu, L. (2026) for the AR(1) parameter estimators `bl` and `fdbc`.

## Citation and license

If you use the package, please cite it (see `CITATION.cff`). MIT license.
