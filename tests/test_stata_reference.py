"""Comparison with the Stata command (needs Stata's abdata.dta: set XTGLS2_ABDATA=path/to/abdata.dta).

Reference values: ``xtgls2 n k w ys if inrange(year, 1978, 1982), <estimator> robust`` (balanced sample, 140 panels).
"""
import os

import numpy as np
import pandas as pd

import xtgls2

try:
    import pytest

    _skip = pytest.skip
except ImportError:  # the tests can also be run without pytest
    def _skip(msg):
        print("skipped:", msg)

# estimator -> {coefficient: (estimate, robust standard error)}
REFERENCE = {
    "pgls": {"k": (0.6435656, 0.0320072), "w": (-0.4021617, 0.1139608), "ys": (0.3977166, 0.0845181), "const": (0.7738313, 0.5528083)},
    "regls": {"k": (0.5960216, 0.0345262), "w": (-0.4040893, 0.1164419), "ys": (0.4300501, 0.0834850)},
    "fegls": {"k": (0.3705914, 0.0508268), "w": (-0.4403333, 0.1177971), "ys": (0.6137603, 0.0946631)},
    "fdgls": {"k": (0.3461885, 0.0528551), "w": (-0.4052176, 0.1171252), "ys": (0.6138442, 0.0953781)},
}


def test_matches_stata_on_abdata():
    path = os.environ.get("XTGLS2_ABDATA")
    if not path or not os.path.exists(path):
        _skip("set XTGLS2_ABDATA to the path of Stata's abdata.dta to run this test")
        return
    df = pd.read_stata(path)
    d = df[(df["year"] >= 1978) & (df["year"] <= 1982)]
    for model, ref in REFERENCE.items():
        r = xtgls2.xtgls2("n k w ys", d, ivar="id", tvar="year", model=model, robust=True)
        for name, (b, se) in ref.items():
            assert abs(r.params[name] - b) < 2e-6, (model, name, r.params[name], b)
            assert abs(r.bse[name] - se) < 2e-6, (model, name, r.bse[name], se)
