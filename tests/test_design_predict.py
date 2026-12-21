"""Variable lists, time variables, predictions and the printed summary."""
import numpy as np
import pandas as pd

import xtgls2
from helpers import make_panel, close
from xtgls2._design import build_design


def test_variable_list_operators_and_factors():
    df = pd.DataFrame({"id": np.repeat([1, 2], 4), "t": np.tile([1, 2, 3, 4], 2), "x": np.arange(8.), "z": np.arange(8.) * 2,
                       "g": [1, 2, 3, 1, 2, 3, 1, 2]})
    X, info = build_design(df, "x L.x D.x L(0/1).z i.g c.x#i.g c.x##c.z".split(), df["id"], df["t"], 1)
    assert list(X.columns)[:7] == ["x", "L.x", "D.x", "z", "L.z", "2.g", "3.g"]
    assert np.isnan(X["L.x"].iloc[0]) and X["L.x"].iloc[1] == 0.0 and X["D.x"].iloc[2] == 1.0
    assert np.isnan(X["L.x"].iloc[4])                      # the lag never crosses panels
    assert "c.x#c.z" in X.columns and "c.x#2.g" in X.columns


def test_lags_and_factors_in_estimation_and_predict():
    df = make_panel(11, kind="bal")
    r = xtgls2.xtgls2("y k L.k i.ind", df, ivar="id", tvar="year", model="regls", robust=True)
    assert "L.k" in r.params.index and "2.ind" in r.params.index
    assert r.nobs == df["id"].nunique() * (df["year"].nunique() - 1)
    p = r.predict(df)
    assert close(p[r.sample].to_numpy(), r.fittedvalues[r.sample].to_numpy(), 1e-10)
    res = r.predict(df, kind="residuals")
    assert close(res[r.sample].to_numpy(), r.resid[r.sample].to_numpy(), 1e-10)


def test_predict_for_all_estimators_and_time_variables():
    df = make_panel(12, kind="holes")
    for model in ("pgls", "regls", "fegls", "fdgls"):
        r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model=model)
        p = r.predict(df)
        assert close(p[r.sample].to_numpy(), r.fittedvalues[r.sample].to_numpy(), 1e-10)
        e = r.predict(df, kind="residuals")
        assert close(e[r.sample].to_numpy(), r.resid[r.sample].to_numpy(), 1e-10)
    # datetime time variable and a step between periods different from 1
    d2 = df.copy()
    d2["date"] = pd.to_datetime(d2["year"].astype(str) + "-06-30")
    a = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="fdgls")
    b = xtgls2.xtgls2("y k w", d2, ivar="id", tvar="date", model="fdgls", time_freq="Y")
    assert close(a.params.to_numpy(), b.params.to_numpy(), 1e-10)
    d3 = df.copy(); d3["year"] = (d3["year"] - 2000) * 5
    c = xtgls2.xtgls2("y k w", d3, ivar="id", tvar="year", model="fdgls", tdelta=5)
    assert close(a.params.to_numpy(), c.params.to_numpy(), 1e-10)


def test_formula_interface_and_summary_text():
    df = make_panel(13, kind="contig")
    r = xtgls2.xtgls2("y ~ k + w", df, ivar="id", tvar="year", model="regls", cov="ar1", igls=True, robust=True)
    text = str(r.summary())
    for token in ("XTGLS2 Estimation Summary", "Parameter Estimates", "General GLS" if False else "Iterated GLS (REGLS)", "lambda_FDBC", "sigma_u", "const"):
        assert token in text, token
    assert r.conf_int().shape == (3, 2)
    w = r.wald_test(["k", "w"])
    assert w["df"] == 2 and 0 <= w["pvalue"] <= 1
    m = xtgls2.XTGLS2.from_formula("y ~ k + w - 1", df, ivar="id", tvar="year", model="pgls")
    assert m.noconstant and m.indepvars == ["k", "w"]
