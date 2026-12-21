"""The vectorised engine against two independent references (per-panel dense code, and a port of xtgls2.mata)."""
import numpy as np

import xtgls2
from helpers import make_panel
from reference_unstructured import ref_fit
from reference_ar1 import R_run, LamErr
from xtgls2._engine import fit_engine

CASES = [("bal", False), ("contig", False), ("holes", False), ("holes", True)]


def test_unstructured_matches_per_panel_reference():
    for kind, gap in CASES:
        df = make_panel(7, kind=kind, calgap=gap)
        for model in ("pgls", "regls", "fegls", "fdgls"):
            for igls in (False, True):
                for robust in (False, True):
                    r = xtgls2.xtgls2("y k w", df, ivar="id", tvar="year", model=model, igls=igls, robust=robust)
                    x = ref_fit(df, model, ["k", "w"], robust=robust, igls=igls)
                    names = list(r.params.index)
                    cols = ["k", "w", "const"] if model in ("pgls", "regls") else ["k", "w"]
                    o = [names.index(c) for c in cols]
                    assert np.abs(r.params.to_numpy()[o] - x["b"]).max() < 1e-9
                    V = r.cov.to_numpy()[np.ix_(o, o)]
                    assert np.abs(V - x["V"]).max() / np.abs(x["V"]).max() < 1e-9


def test_ar1_matches_port_of_the_stata_mata_code():
    from reference_common import make_data
    cases = [("bal", np.arange(1, 7), "none"), ("contig", np.arange(1, 7), "contig"),
             ("holes", np.arange(1, 7), "holes"), ("calgap", np.array([1, 2, 3, 5, 6, 7]), "holes")]
    for name, tau, miss in cases:
        X, y, M = make_data(11, 140, tau, miss, lam=0.45, k=3)
        for model, lamest, cpos in [(1, "ac", 0), (2, "fdbc", 0), (2, "bl", 0), (3, "fdbc", None)]:
            Xm = X.copy()
            if cpos is not None:
                Xm[:, :, 0] = 1.0
            for igls in (False, True):
                for nmk in (False, True):
                    try:
                        r = R_run(model, Xm, y, M, tau, lamest, igls, nmk, True, cpos)
                    except LamErr:
                        continue
                    ii, tt = np.nonzero(M)
                    out = fit_engine(y[ii, tt], Xm[ii, tt, :], ii, tau[tt].astype(float), model=model, cpos=cpos,
                                     robust=True, igls=igls, nmk=nmk, ar1=True, lamest=lamest, lamcap=0.9999)
                    assert abs(r["lam"] - out["lam"]) < 1e-9
                    assert np.abs(r["b"] - out["b"]).max() < 1e-9
                    assert np.abs(r["Vr"] - out["V"]).max() / np.abs(r["Vr"]).max() < 1e-9
                    assert abs(r["s2eta"] - out["sigma_eta"] ** 2) / abs(r["s2eta"]) < 1e-9
