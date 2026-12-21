"""Theoretical properties of the estimators."""
import numpy as np

import xtgls2
from helpers import make_panel, close


def test_fegls_equals_fdgls_with_ar1_when_there_are_no_gaps():
    # the note on the generalized formulas: lambda is estimated in the same way, so FEGLS = FDGLS (no gaps)
    for kind in ("bal", "contig"):
        df = make_panel(3, kind=kind)
        fe = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="fegls", cov="ar1", robust=True)
        fd = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="fdgls", cov="ar1", robust=True)
        assert abs(fe.lam - fd.lam) < 1e-10
        assert close(fe.params, fd.params, 1e-10)
        assert close(fe.bse, fd.bse, 1e-10)


def test_unit_scores_sum_to_zero_at_the_solution():
    for kind in ("bal", "holes"):
        df = make_panel(5, kind=kind)
        for model in ("pgls", "regls", "fegls", "fdgls"):
            for cov in ("unstructured", "ar1"):
                r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model=model, cov=cov)
                assert np.abs(r.unit_scores.sum()).max() < 1e-7


def test_log_likelihood_of_iterated_gls_balanced():
    df = make_panel(2, kind="bal")
    r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls", igls=True)
    N, T = r.n_groups, r.n_periods
    U = r.resid.to_numpy().reshape(N, T)
    Om = r.omega.to_numpy()
    ll = -0.5 * (N * T * np.log(2 * np.pi) + N * np.linalg.slogdet(Om)[1] + np.einsum("nt,ts,ns->", U, np.linalg.inv(Om), U))
    assert abs(ll - r.loglik) < 1e-6 * abs(ll)
    assert r.converged and r.iterations > 1


def test_pgls_unbalanced_reduces_to_balanced_formula_when_balanced():
    df = make_panel(1, kind="bal")
    r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model="pgls")
    # first step OLS, Omega = U'U/N, GLS with inv(Omega) for every panel
    X = np.column_stack([df["k"], df["w"], np.ones(len(df))]).reshape(r.n_groups, r.n_periods, 3)
    y = df["y"].to_numpy().reshape(r.n_groups, r.n_periods)
    X2 = X.reshape(-1, 3)
    b0 = np.linalg.solve(X2.T @ X2, X2.T @ y.reshape(-1))
    U = y - X @ b0
    Om = U.T @ U / r.n_groups
    Oi = np.linalg.inv(Om)
    A = np.einsum("ntk,ts,nsl->kl", X, Oi, X)
    b = np.linalg.solve(A, np.einsum("ntk,ts,ns->k", X, Oi, y))
    assert close(r.params.to_numpy(), b, 1e-10)
