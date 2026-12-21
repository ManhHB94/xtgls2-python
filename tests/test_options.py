"""Options: weights, clusters, small-sample, lambda, Omega repair, error messages."""
import numpy as np
import pandas as pd

import xtgls2
from helpers import make_panel, raises, close


def _scaled(df, cols, wcol):
    """data multiplied by sqrt(normalised weight): the transformation that weighting stands for."""
    sw = np.sqrt(df[wcol] / df[wcol].mean())
    out = df.copy()
    for c in cols:
        out[c + "2"] = df[c] * sw
    out["c2"] = sw
    return out


def test_aweights_equal_ols_style_transformation():
    df = make_panel(4, kind="holes")
    d2 = _scaled(df, ["y", "k", "w"], "wgt")
    for model in ("pgls", "fegls", "fdgls"):
        for robust in (False, True):
            r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model=model, aweight="wgt", robust=robust)
            if model == "pgls":
                q = xtgls2.xtgls2("y2 k2 w2 c2", d2, ivar="id", tvar="year", model=model, noconstant=True, robust=robust)
                assert close(r.params.to_numpy(), q.params.to_numpy(), 1e-9)
                assert close(r.bse.to_numpy(), q.bse.to_numpy(), 1e-9)
            else:
                d3 = d2.copy()
                q = xtgls2.xtgls2("y2 k2 w2", d3, ivar="id", tvar="year", model=model, robust=robust)
                assert close(r.params.to_numpy(), q.params.to_numpy(), 1e-9)
                assert close(r.bse.to_numpy(), q.bse.to_numpy(), 1e-9)
    # pweights imply robust standard errors
    r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", pweight="wgt")
    assert r.summary().as_text().count("Robust") >= 1


def test_cluster_variance_from_unit_scores():
    df = make_panel(6, kind="holes")
    r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls", cluster="grp")
    S = r.unit_scores.copy()
    g = df.groupby("id")["grp"].first().loc[S.index]
    Sc = S.groupby(g.to_numpy()).sum().to_numpy()
    C = Sc.shape[0]
    Ainv = r.cov_model.to_numpy()
    V = C / (C - 1) * Ainv @ (Sc.T @ Sc) @ Ainv
    assert close(r.cov.to_numpy(), V, 1e-10)
    assert r.n_clusters == 3
    # clustering by the panel variable is the default robust estimator
    a = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", cluster="id")
    b = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", robust=True)
    assert close(a.cov.to_numpy(), b.cov.to_numpy(), 1e-12)
    # a cluster variable that cuts panels is rejected
    df["bad"] = (df["year"] > 2002).astype(int)
    msg = raises(xtgls2.XTGLS2Error, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", cluster="bad")
    assert "constant within panel" in msg


def test_small_sample_options():
    df = make_panel(8, kind="bal")
    a = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls")
    b = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls", nmk=True)
    assert close(b.cov.to_numpy(), a.cov.to_numpy() * a.nobs / (a.nobs - 3), 1e-10)
    assert not b.small_sample                       # unstructured Omega: z and chi-square stay
    c = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls", cov="ar1", nmk=True, robust=True)
    assert c.small_sample and c.df_resid == c.n_groups - 1
    d = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="fegls", cov="ar1", nmk=True)
    assert d.small_sample and d.df_resid == d.nobs - d.n_groups - 2
    assert np.isfinite(d.fvalue) and 0 <= d.f_pvalue <= 1


def test_lambda_options():
    df = make_panel(9, kind="bal", lam=0.9)
    r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls", cov="ar1", lamcap=0.5)
    assert abs(r.lam - 0.5) < 1e-12 and r.lam_raw > 0.5
    assert any("capped" in n for n in r.notes)
    f = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls", cov="ar1", lam=0.3)
    assert abs(f.lam - 0.3) < 1e-12 and np.isfinite(f.sigma_e)
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", model="pgls", lamest="fdbc", cov="ar1")
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", model="fegls", lamest="ac", cov="ar1")
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", model="pgls", lamest="ac")
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", cov="ar1", lam=1.5)


def test_omega_repair_for_unbalanced_panels():
    # a dominant unit effect and almost no idiosyncratic noise: the pairwise Omega is nearly singular
    found = False
    for seed in range(60):
        df = make_panel(seed, N=140, T=4, kind="holes", noise=0.03, mu_sd=2.0, lam=0.0, xcorr=0.0)
        try:
            r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls")
        except xtgls2.XTGLS2Error:
            continue
        if r.omega_repairs:
            found = True
            msg = raises(xtgls2.XTGLS2Error, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", model="pgls", nopdfix=True)
            assert "not positive definite" in msg
            assert any("positive definite" in n for n in r.notes)
            assert np.linalg.eigvalsh(r.omega.to_numpy()).min() > 0
            break
    assert found


def test_singletons_collinearity_subset_and_errors():
    df = make_panel(10, kind="holes")
    extra = pd.DataFrame({"id": [9999], "year": [2000], "k": [0.1], "w": [0.2], "y": [1.0], "ind": [1], "grp": [1], "wgt": [1.0]})
    d2 = pd.concat([df, extra], ignore_index=True)
    r = xtgls2.xtgls2("y k w", d2, ivar="id", tvar="year", model="fegls")
    n_single = int((d2.groupby("id").size() == 1).sum())
    assert n_single >= 1 and r.n_singletons == n_single and any("singleton" in n for n in r.notes)
    df["k2"] = 2 * df["k"]
    r = xtgls2.xtgls2("y k w k2", df, ivar="id", tvar="year", model="pgls")
    assert "k2" in r.dropped and "k2" not in r.params.index
    s = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", subset="year > 2001")
    assert s.nobs == int((df["year"] > 2001).sum())
    # errors
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", model="regls", aweight="wgt")
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", aweight="wgt", pweight="wgt")
    raises(ValueError, xtgls2.xtgls2, "y k w", df, ivar="id", tvar="year", model="fdgls", **{"cov": "other"})
    raises(ValueError, xtgls2.xtgls2, "y k i.ind", df, ivar="id", tvar="year", model="fdgls")
    dup = pd.concat([df, df.iloc[:1]], ignore_index=True)
    raises(xtgls2.XTGLS2Error, xtgls2.xtgls2, "y k w", dup, ivar="id", tvar="year")
    neg = df.copy(); neg.loc[neg.index[0], "wgt"] = -1.0
    raises(ValueError, xtgls2.xtgls2, "y k w", neg, ivar="id", tvar="year", aweight="wgt")
    varying = df.copy(); varying["wgt2"] = np.arange(len(varying)) % 3 + 1.0
    raises(xtgls2.XTGLS2Error, xtgls2.xtgls2, "y k w", varying, ivar="id", tvar="year", model="fegls", aweight="wgt2")
    xtgls2.xtgls2("y k w", varying, ivar="id", tvar="year", model="pgls", aweight="wgt2")   # allowed with pgls
