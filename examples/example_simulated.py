"""Run all estimators on a simulated unbalanced panel with AR(1) errors."""
import numpy as np
import pandas as pd

import xtgls2

rng = np.random.default_rng(1)
rows = []
for i in range(300):
    mu, e = rng.normal(), rng.normal()
    for t in range(2000, 2008):
        e = 0.6 * e + rng.normal() * 0.5
        if rng.uniform() < 0.1:          # missing observations -> unbalanced panel
            continue
        k, w = rng.normal() + 0.5 * mu, rng.normal()
        rows.append((i, t, k, w, 1.0 + 0.7 * k - 0.4 * w + mu + e))
df = pd.DataFrame(rows, columns=["id", "year", "k", "w", "y"])

for model in ("pgls", "regls", "fegls", "fdgls"):
    res = xtgls2.xtgls2("y k w", data=df, ivar="id", tvar="year", model=model, robust=True)
    print(res.summary())
    print()

# AR(1) error structure, iterated GLS, clustered standard errors
res = xtgls2.xtgls2("y k w", data=df, ivar="id", tvar="year", model="fegls", cov="ar1", igls=True, robust=True)
print(res.summary())
print("lambda =", round(res.lam, 4), "| sigma_e =", round(res.sigma_e, 4))
