"""Arellano-Bond data (Stata's abdata): xtgls2 n k w ys, fegls robust."""
import pandas as pd

import xtgls2

df = pd.read_stata("https://www.stata-press.com/data/r18/abdata.dta")
res = xtgls2.xtgls2("n k w ys", data=df, ivar="id", tvar="year", model="fegls", robust=True)
print(res.summary())

# dynamic specification with a lag of the dependent variable and year dummies, AR(1) errors
res = xtgls2.xtgls2("n L.n k w ys i.year", data=df, ivar="id", tvar="year", model="regls", cov="ar1", robust=True)
print(res.summary())
