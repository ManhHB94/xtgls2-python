"""User interface: the :class:`XTGLS2` estimator and the :func:`xtgls2` convenience function."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ._design import DesignInfo, build_design, _lag
from ._engine import XTGLS2Error, fit_engine
from .results import XTGLS2Results

_MODELS = {
    "pgls": "pgls", "p": "pgls", "ols": "pgls", "pooled": "pgls",
    "regls": "regls", "re": "regls", "random": "regls",
    "fegls": "fegls", "fe": "fegls", "fixed": "fegls",
    "fdgls": "fdgls", "fd": "fdgls", "firstdiff": "fdgls",
}
_CODE = {"pgls": 1, "regls": 2, "fegls": 3, "fdgls": 4}


class XTGLS2:
    """General GLS estimators for large-N, small-T panel data (Stata ``xtgls2`` v3.0).

    Parameters
    ----------
    data : DataFrame
    depvar : str
        Dependent variable (time-series operators such as ``"D.y"`` are allowed).
    indepvars : str or list of str
        Stata-style variable list: ``"x1 x2 L.x3 i.year c.x1#c.x2"`` (operators ``L. F. D. S.``,
        factor variables ``i. ib#. c.`` and interactions ``# ##``).  Factor variables are not
        allowed with ``fdgls``.
    ivar, tvar : str
        Panel and time variables (numeric time, or datetime together with ``time_freq``).
    model : {"pgls", "regls", "fegls", "fdgls"}
        Pooled, random-effects, fixed-effects (Helmert) or first-difference GLS.  The Stata
        abbreviations ``"p"``, ``"re"``, ``"fe"``, ``"fd"`` and ``"ols"`` are accepted.
    noconstant : bool
        Suppress the constant (always the case for ``fegls`` and ``fdgls``).
    igls : bool
        Iterated GLS.
    robust : bool
        Cluster-robust variance (clusters = panels unless ``cluster`` is given).
    cluster : str, optional
        Cluster variable; each panel must belong to a single cluster.  Implies ``robust``.
    nmk : bool
        Small-sample adjustments (N-k); with ``cov="ar1"`` also t and F statistics.
    aweight, pweight : str, optional
        Name of the weight column.  ``pweight`` implies ``robust``; weights are not allowed with
        ``regls`` and must be constant within panel (except ``aweight`` with ``pgls``).
    cov : {"unstructured", "ar1"}
        Error covariance matrix.
    lamest : {"ac", "fdbc", "bl"}, optional
        Estimator of the autocorrelation parameter lambda (``cov="ar1"``): ``ac`` (pgls only),
        ``fdbc`` (default for regls, the only choice for fegls / fdgls) or ``bl`` (regls only).
    lam : float, optional
        Fix lambda instead of estimating it (``cov="ar1"``).
    lamcap : float
        Estimated lambda is capped at +-lamcap (pgls, regls) or [-lamcap, 1] (fegls, fdgls).
    nopdfix, pdfloor : bool, float
        Do not repair an Omega that is not positive definite (unbalanced panels); floor of the
        repair, relative to the largest eigenvalue.
    level : float
        Confidence level.
    iterate, tolerance : int, float
        Iterated GLS: maximum number of iterations and tolerance on the coefficient vector.
    tdelta : float
        Spacing of the time variable between two consecutive periods (default 1).
    time_freq : str, optional
        Pandas frequency ('Y', 'Q', 'M', 'W', 'D') when ``tvar`` is a datetime column.
    subset : boolean array / Series or query string, optional
        Estimation subset (Stata ``if``).
    """

    def __init__(self, data, depvar, indepvars=None, *, ivar, tvar, model="pgls", noconstant=False, igls=False,
                 robust=False, cluster=None, nmk=False, aweight=None, pweight=None, cov="unstructured",
                 lamest=None, lam=None, lamcap=0.99, nopdfix=False, pdfloor=0.01, level=0.95, iterate=300,
                 tolerance=1e-7, tdelta=1.0, time_freq=None, subset=None):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        m = _MODELS.get(str(model).lower())
        if m is None:
            raise ValueError("model must be pgls, regls, fegls or fdgls")
        self.data = data
        self.depvar = depvar
        if indepvars is None:
            indepvars = []
        self.indepvars = indepvars.split() if isinstance(indepvars, str) else list(indepvars)
        self.ivar, self.tvar, self.model = ivar, tvar, m
        self.noconstant = bool(noconstant) or m in ("fegls", "fdgls")
        self.igls, self.nmk = bool(igls), bool(nmk)
        self.cluster = cluster
        if aweight and pweight:
            raise ValueError("specify only one of aweight and pweight")
        self.wvar, self.wtype = (aweight, "aweight") if aweight else ((pweight, "pweight") if pweight else (None, None))
        if self.wvar and m == "regls":
            raise ValueError("weights are not allowed with regls")
        self.robust = bool(robust) or bool(cluster) or self.wtype == "pweight"
        c = str(cov).lower()
        if c in ("unstructured", "unstr", "un", "unrestricted"):
            self.ar1 = False
        elif c == "ar1":
            self.ar1 = True
        else:
            raise ValueError("cov must be 'unstructured' or 'ar1'")
        if (lamest is not None or lam is not None) and not self.ar1:
            raise ValueError("lamest and lam require cov='ar1'")
        if lamest is not None:
            lamest = str(lamest).lower()
            if lamest not in ("ac", "fdbc", "bl"):
                raise ValueError("lamest must be ac, fdbc or bl")
            if lamest == "ac" and m != "pgls":
                raise ValueError("lamest='ac' is only available with pgls")
            if lamest == "bl" and m != "regls":
                raise ValueError("lamest='bl' is only available with regls")
            if lamest == "fdbc" and m == "pgls":
                raise ValueError("lamest='fdbc' is not available with pgls (use 'ac')")
        self.lamest = lamest if lamest is not None else ("ac" if m == "pgls" else "fdbc")
        if lam is not None:
            hi = 1.0 if m in ("fegls", "fdgls") else None
            if (m in ("pgls", "regls") and not -1 < lam < 1) or (hi and not -1 < lam <= 1):
                raise ValueError("lam must lie in (-1, 1) (fegls, fdgls: (-1, 1])")
        self.lam = lam
        if not 0 < lamcap < 1:
            raise ValueError("lamcap must be in (0, 1)")
        if not 0 < pdfloor < 1:
            raise ValueError("pdfloor must be in (0, 1)")
        self.lamcap, self.nopdfix, self.pdfloor = lamcap, bool(nopdfix), pdfloor
        self.level, self.iterate, self.tolerance = level, int(iterate), float(tolerance)
        self.tdelta, self.time_freq, self.subset = float(tdelta), time_freq, subset
        self._info = DesignInfo(tokens=self.indepvars)

    # ------------------------------------------------------------------------------------------
    def _time_values(self, s: pd.Series) -> np.ndarray:
        if pd.api.types.is_datetime64_any_dtype(s):
            freq = self.time_freq
            if freq is None:
                uniq = pd.DatetimeIndex(np.unique(s.dropna()))
                freq = pd.infer_freq(uniq) if len(uniq) >= 3 else None
                if freq is None:
                    raise ValueError("tvar is a datetime column: give time_freq ('Y', 'Q', 'M', 'W', 'D')")
            return pd.PeriodIndex(s, freq=freq).asi8.astype(float)
        if not pd.api.types.is_numeric_dtype(s):
            raise TypeError("tvar must be numeric or datetime")
        return s.to_numpy(float)

    def _prepare(self, data: pd.DataFrame, *, need_y=True):
        for col in (self.ivar, self.tvar):
            if col not in data.columns:
                raise KeyError(f"variable '{col}' not found")
        uid_raw = data[self.ivar].to_numpy()
        tval = self._time_values(data[self.tvar])
        allow_factor = self.model != "fdgls"
        X_df, _ = build_design(data, self.indepvars, uid_raw, tval, self.tdelta, allow_factor=allow_factor, info=self._info)
        y = None
        if need_y:
            ydf, _ = build_design(data, [self.depvar], uid_raw, tval, self.tdelta, allow_factor=False)
            y = ydf.iloc[:, 0].to_numpy(float)
        return uid_raw, tval, X_df, y

    # ------------------------------------------------------------------------------------------
    def fit(self) -> XTGLS2Results:
        data = self.data
        if self.subset is not None:
            sub = self.subset
            data = data.query(sub) if isinstance(sub, str) else data.loc[np.asarray(sub, bool)]
        uid_raw, tval, X_df, y = self._prepare(data)
        k_x = X_df.shape[1]
        hascons = not self.noconstant
        names = list(X_df.columns) + (["const"] if hascons else [])
        if not names:
            raise ValueError("no regressors")
        Xarr = X_df.to_numpy(float)
        if hascons:
            Xarr = np.column_stack([Xarr, np.ones(len(Xarr))])
        ok = np.isfinite(y) & np.isfinite(Xarr).all(1) & np.isfinite(tval) & pd.notna(uid_raw)
        wv = None
        if self.wvar:
            wv = pd.to_numeric(data[self.wvar], errors="coerce").to_numpy(float)
            if np.nanmin(np.where(np.isfinite(wv), wv, 0.0)) < 0:
                raise ValueError("negative weights are not allowed")
            ok &= np.isfinite(wv) & (wv > 0)
        clid = None
        if self.cluster:
            cl = data[self.cluster]
            ok &= cl.notna().to_numpy()
            clid = pd.factorize(cl)[0]
        if not ok.any():
            raise XTGLS2Error("no observations")
        pos = np.flatnonzero(ok)
        uid_codes, uniq_units = pd.factorize(pd.Series(uid_raw[pos]))
        tv = tval[pos]
        wsel = wv[pos] if wv is not None else None
        if wsel is not None:
            wmin = pd.Series(wsel).groupby(uid_codes).min()
            wmax = pd.Series(wsel).groupby(uid_codes).max()
            if (wmax - wmin > 1e-12 * np.maximum(1.0, wmax)).any() and not (self.wtype == "aweight" and self.model == "pgls"):
                raise XTGLS2Error("weights must be constant within panel (only aweights with pgls may vary)")
        eng = fit_engine(
            y[pos], Xarr[pos], uid_codes, tv, model=_CODE[self.model], cpos=(k_x if hascons else None),
            w=wsel, clid=(clid[pos] if clid is not None else None), igls=self.igls, robust=self.robust,
            nmk=self.nmk, ar1=self.ar1, lamest=(self.lamest if self.ar1 else None), lam=self.lam,
            lamcap=self.lamcap, nopdfix=self.nopdfix, pdfloor=self.pdfloor, maxit=self.iterate,
            tol=self.tolerance, tdelta=self.tdelta)
        keep = eng["keep"]
        kept = [n for n, kp in zip(names, keep) if kp]
        dropped = [n for n, kp in zip(names, keep) if not kp]
        tgrid = np.unique(tv[np.isin(uid_codes, np.arange(len(uniq_units)))])
        notes = []
        if eng["nsing"]:
            what = ("no within variation" if self.model == "fegls" else "no usable first difference")
            notes.append(f"{eng['nsing']} singleton panel(s) dropped ({what})")
        if eng["omega_nfix"]:
            notes.append(f"Omega was not positive definite (smallest eigenvalue {eng['omega_mineig']:.4g}); eigenvalues below "
                         f"{self.pdfloor:g} x the largest were raised ({eng['omega_nfix']} of {eng['iterations']} iteration(s))")
        if self.ar1 and eng["lam_capped"]:
            notes.append(f"estimated lambda ({eng['lam_raw']:.4f}) was capped at {eng['lam']:.4f} (lamcap)")
        if self.igls and not eng["converged"]:
            notes.append("iterated GLS did not converge")
        used_units = uniq_units[eng["units"]]
        sample_index = data.index[pos[eng["rows_used"]]]
        spec = dict(model=self.model, igls=self.igls, ar1=self.ar1, robust=self.robust, cluster=self.cluster,
                    ivar=self.ivar, wtype=self.wtype, lam=self.lam, lamest_used=self.lamest, nmk=self.nmk)
        tg_labels = np.unique(tv)
        res = XTGLS2Results(spec=spec, eng=eng, names=kept, dropped=dropped, units=used_units, data_index=data.index,
                            sample_index=sample_index, depvar=self.depvar, level=self.level, grid_times=tg_labels,
                            design=_Predictor(self, names, keep, hascons), notes=notes)
        return res

    @classmethod
    def from_formula(cls, formula: str, data: pd.DataFrame, **kw):
        dep, rhs = formula.split("~")
        rhs = re.sub(r"-\s*1\b", "+ -1", rhs)
        toks = [t.strip() for t in rhs.split("+") if t.strip()]
        if "-1" in toks or "0" in toks:
            kw["noconstant"] = True
            toks = [t for t in toks if t not in ("-1", "0")]
        toks = [t for t in toks if t != "1"]
        return cls(data, dep.strip(), toks, **kw)


class _Predictor:
    """Rebuilds the design matrix on new data (used by ``results.predict``)."""

    def __init__(self, model: XTGLS2, names, keep, hascons):
        self.m, self.names, self.keep, self.hascons = model, names, keep, hascons

    def predict(self, res, data, kind):
        m = self.m
        uid_raw, tval, X_df, _ = m._prepare(data, need_y=False)
        Xarr = X_df.to_numpy(float)
        if self.hascons:
            Xarr = np.column_stack([Xarr, np.ones(len(Xarr))])
        xb = Xarr[:, self.keep] @ res.params.to_numpy()
        if m.model == "fdgls":
            xb = xb - _lag(xb, uid_raw, tval, 1, m.tdelta)
        if kind == "xb":
            return pd.Series(xb, index=data.index, name="xb")
        ydf, _ = build_design(data, [m.depvar], uid_raw, tval, m.tdelta, allow_factor=False)
        y = ydf.iloc[:, 0].to_numpy(float)
        if m.model == "fdgls":
            y = y - _lag(y, uid_raw, tval, 1, m.tdelta)
        return pd.Series(y - xb, index=data.index, name="resid")


def xtgls2(spec, data, *, ivar, tvar, **kw) -> XTGLS2Results:
    """Stata-like entry point:  ``xtgls2("n k w ys", data=df, ivar="id", tvar="year", model="fegls", robust=True)``.

    ``spec`` is a Stata variable list (dependent variable first) or a formula ``"n ~ k + w + ys"``.
    Returns the fitted :class:`XTGLS2Results`.
    """
    if "~" in spec:
        return XTGLS2.from_formula(spec, data, ivar=ivar, tvar=tvar, **kw).fit()
    toks = spec.split()
    return XTGLS2(data, toks[0], toks[1:], ivar=ivar, tvar=tvar, **kw).fit()
