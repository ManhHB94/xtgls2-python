"""Results container and text summary of xtgls2 estimations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_TITLES = {
    "pgls": "Pooled GLS (PGLS)",
    "regls": "Random-effects GLS (REGLS)",
    "fegls": "Fixed-effects GLS (FEGLS)",
    "fdgls": "First-difference GLS (FDGLS)",
}


def _fmt(x, w=10, d=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return " " * (w - 1) + "."
    return f"{x:{w}.{d}f}"


class Summary:
    """Text summary (``print(res.summary())``)."""

    def __init__(self, text: str, table: pd.DataFrame):
        self._text = text
        self.table = table

    def as_text(self) -> str:
        return self._text

    def __str__(self) -> str:
        return self._text

    __repr__ = __str__

    def _repr_html_(self) -> str:
        return "<pre>" + self._text.replace("<", "&lt;") + "</pre>"


class XTGLS2Results:
    """Estimation results of :class:`xtgls2.XTGLS2` (attribute names follow statsmodels / linearmodels)."""

    def __init__(self, *, spec, eng, names, dropped, units, data_index, sample_index, depvar, level,
                 grid_times, design, notes):
        self._spec = spec
        self._eng = eng
        self.model = spec["model"]
        self.depvar = depvar
        self.level = level
        self.names = list(names)
        self.dropped = list(dropped)
        self.params = pd.Series(eng["b"], index=self.names, name="coef")
        self.cov = pd.DataFrame(eng["V"], index=self.names, columns=self.names)
        self.cov_model = pd.DataFrame(eng["Vmb"], index=self.names, columns=self.names)
        self.bse = pd.Series(np.sqrt(np.diag(eng["V"])), index=self.names, name="std err")
        self.small_sample = bool(eng["tmode"])
        self.tvalues = self.params / self.bse
        self.tvalues.name = "t" if self.small_sample else "z"
        if self.small_sample:
            self.pvalues = pd.Series(2 * stats.t.sf(np.abs(self.tvalues), eng["df_r"]), index=self.names, name="P>|t|")
        else:
            self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.tvalues)), index=self.names, name="P>|z|")
        self.nobs = int(eng["nobs"])
        self.n_groups = int(eng["N"])
        self.n_periods = int(eng["T"])
        self.n_clusters = int(eng["nC"])
        self.df_model = int(eng["df_m"])
        self.df_resid = eng["df_r"] if self.small_sample else np.nan
        self.chi2 = eng["chi2"]
        if self.small_sample and self.df_model > 0:
            self.fvalue = eng["chi2"] / self.df_model
            self.f_pvalue = float(stats.f.sf(self.fvalue, self.df_model, eng["df_r"]))
            self.chi2_pvalue = np.nan
        else:
            self.fvalue = self.f_pvalue = np.nan
            self.chi2_pvalue = float(stats.chi2.sf(eng["chi2"], self.df_model)) if self.df_model > 0 else np.nan
        self.rsquared = eng["r2_o"]
        self.rsquared_within = eng["r2_w"]
        self.rsquared_between = eng["r2_b"]
        self.loglik = eng["ll"]
        self.iterations = eng["iterations"]
        self.converged = eng["converged"]
        self.lam = eng["lam"]
        self.lam_raw = eng["lam_raw"]
        self.sigma_e = eng["sigma_e"]
        self.sigma_u = eng["sigma_u"]
        self.sigma_eta = eng["sigma_eta"]
        self.theta = (eng["theta_min"], eng["theta_avg"], eng["theta_max"])
        self.omega_repairs = eng["omega_nfix"]
        self.omega_min_eigenvalue = eng["omega_mineig"]
        self.n_singletons = eng["nsing"]
        self.weights_mean = eng["wmean"]
        self.weights_vary = eng["wvary"]
        self.tdiff = eng["tdiff"]
        self.notes = list(notes)
        self.units = np.asarray(units)
        labels = list(grid_times)
        if self.model == "fdgls":
            labels = list(eng["tdiff"])
        self.omega = pd.DataFrame(eng["Omega"], index=list(grid_times) if self.model == "fegls" else labels,
                                  columns=list(grid_times) if self.model == "fegls" else labels)
        self.omega0 = pd.DataFrame(eng["Omega0"])
        self.sample = pd.Series(False, index=data_index, name="sample")
        self.sample.loc[sample_index] = True
        self.fittedvalues = pd.Series(np.nan, index=data_index, name="fitted")
        self.fittedvalues.loc[sample_index] = eng["fitted"]
        self.resid = pd.Series(np.nan, index=data_index, name="resid")
        self.resid.loc[sample_index] = eng["resid"]
        self.unit_scores = pd.DataFrame(eng["scores"], index=pd.Index(self.units, name="unit"), columns=self.names)
        self._design = design

    # ---------------------------------------------------------------------------------------
    def conf_int(self, alpha: float | None = None) -> pd.DataFrame:
        alpha = 1.0 - self.level if alpha is None else alpha
        crit = stats.t.ppf(1 - alpha / 2, self._eng["df_r"]) if self.small_sample else stats.norm.ppf(1 - alpha / 2)
        lo, hi = f"{alpha / 2:.3f}", f"{1 - alpha / 2:.3f}"
        return pd.DataFrame({lo: self.params - crit * self.bse, hi: self.params + crit * self.bse})

    def cov_params(self) -> pd.DataFrame:
        return self.cov

    def wald_test(self, names=None, R=None, q=None) -> dict:
        """Wald test of linear restrictions R b = q (default: the listed coefficients are jointly zero)."""
        k = len(self.names)
        if R is None:
            names = list(names) if names is not None else [n for n in self.names if n != "const"]
            R = np.zeros((len(names), k))
            for i, nme in enumerate(names):
                R[i, self.names.index(nme)] = 1.0
        R = np.atleast_2d(np.asarray(R, float))
        q = np.zeros(R.shape[0]) if q is None else np.asarray(q, float)
        d = R @ self.params.to_numpy() - q
        M = R @ self.cov.to_numpy() @ R.T
        stat = float(d @ np.linalg.solve(M, d))
        df = R.shape[0]
        if self.small_sample:
            f = stat / df
            return {"statistic": f, "df": (df, self._eng["df_r"]), "pvalue": float(stats.f.sf(f, df, self._eng["df_r"])), "kind": "F"}
        return {"statistic": stat, "df": df, "pvalue": float(stats.chi2.sf(stat, df)), "kind": "chi2"}

    def predict(self, data: pd.DataFrame | None = None, kind: str = "xb") -> pd.Series:
        """Linear prediction ('xb') or residuals ('residuals'); fdgls predicts the first difference."""
        if kind not in ("xb", "residuals", "resid"):
            raise ValueError("kind must be 'xb' or 'residuals'")
        if data is None:
            return self.fittedvalues if kind == "xb" else self.resid
        return self._design.predict(self, data, kind)

    # ---------------------------------------------------------------------------------------
    def to_frame(self) -> pd.DataFrame:
        ci = self.conf_int()
        out = pd.DataFrame({"coef": self.params, "std err": self.bse,
                            ("t" if self.small_sample else "z"): self.tvalues,
                            ("P>|t|" if self.small_sample else "P>|z|"): self.pvalues})
        out[ci.columns[0]] = ci.iloc[:, 0]
        out[ci.columns[1]] = ci.iloc[:, 1]
        return out

    def summary(self) -> Summary:
        e = self._eng
        s = self._spec
        W = 78
        est = ("Iterated GLS (" if s["igls"] else "General GLS (") + self.model.upper() + ")"
        cov = "AR(1)" if s["ar1"] else "Unstructured"
        if s["robust"]:
            cl = s["cluster"] if s["cluster"] else s["ivar"]
            vce = f"Robust, clustered by {cl} ({self.n_clusters} clusters)"
        else:
            vce = "Nonrobust"
        left = [
            ("Dep. variable:", str(self.depvar)),
            ("Estimator:", est),
            ("Error covariance:", cov),
            ("No. observations:", f"{self.nobs}"),
            ("No. groups:", f"{self.n_groups}"),
            ("Time periods:", f"{self.n_periods}"),
            ("Obs per group (min/avg/max):", f"{e['g_min']}/{e['g_avg']:.1f}/{e['g_max']}"),
        ]
        stat_name = "F" if self.small_sample else "Chi-square"
        right = []
        right.append(("R-squared (within):", _fmt(self.rsquared_within, 9, 4)))
        right.append(("R-squared (between):", _fmt(self.rsquared_between, 9, 4)))
        right.append(("R-squared (overall):", _fmt(self.rsquared, 9, 4)))
        if self.df_model > 0:
            if self.small_sample:
                right.append((f"F({self.df_model}, {int(self.df_resid)}):", _fmt(self.fvalue, 9, 3)))
                right.append(("Prob > F:", _fmt(self.f_pvalue, 9, 4)))
            else:
                right.append((f"Wald chi2({self.df_model}):", _fmt(self.chi2, 9, 3)))
                right.append(("Prob > chi2:", _fmt(self.chi2_pvalue, 9, 4)))
        if np.isfinite(self.loglik):
            right.append(("Log-likelihood:", _fmt(self.loglik, 9, 3)))
        rows = max(len(left), len(right))
        left += [("", "")] * (rows - len(left))
        right += [("", "")] * (rows - len(right))
        lines = []
        title = "XTGLS2 Estimation Summary"
        lines.append(title.center(W))
        lines.append("=" * W)
        for (a, b), (c, d) in zip(left, right):
            lines.append(f"{a:<20}{b:>22}   {c:<24}{d:>9}".rstrip())
        lines.append(f"{'Covariance:':<18}{vce}")
        if s["ar1"]:
            lab = {"ac": "AC", "fdbc": "FDBC", "bl": "BL"}[s["lamest_used"]] if s["lam"] is None else "fixed"
            txt = f"lambda_{lab} = {self.lam:.6f}   sigma_e = {self.sigma_e:.6f}"
            if self.model == "regls":
                txt += f"   sigma_u = {self.sigma_u:.6f}"
            lines.append(f"{'AR(1) parameters:':<18}{txt}")
        elif self.model == "regls" and np.isfinite(self.sigma_e):
            lines.append(f"{'RE (Swamy-Arora):':<18}sigma_e = {self.sigma_e:.6f}   sigma_u = {self.sigma_u:.6f}")
        if s["igls"]:
            lines.append(f"{'Iterations:':<18}{self.iterations} ({'converged' if self.converged else 'NOT converged'})")
        if self.weights_mean != 1.0 or s["wtype"]:
            lines.append(f"{'Weights:':<18}{s['wtype']} (mean {self.weights_mean:.6g})")
        lines.append("")
        lines.append("Parameter Estimates".center(W))
        lines.append("=" * W)
        ci = self.conf_int()
        hdr = f"{'':<14}{'coef':>10}{'std err':>10}{('t' if self.small_sample else 'z'):>9}{('P>|t|' if self.small_sample else 'P>|z|'):>9}"
        hdr += f"{('[' + ci.columns[0]):>11}{(ci.columns[1] + ']'):>10}"
        lines.append(hdr)
        lines.append("-" * W)
        for nme in self.names:
            lines.append(f"{nme[:13]:<14}{self.params[nme]:>10.4f}{self.bse[nme]:>10.4f}{self.tvalues[nme]:>9.2f}"
                         f"{self.pvalues[nme]:>9.3f}{ci.loc[nme].iloc[0]:>11.4f}{ci.loc[nme].iloc[1]:>10.4f}")
        lines.append("=" * W)
        for nt in self.notes:
            lines.append("Note: " + nt)
        if self.dropped:
            lines.append("Note: dropped because of collinearity: " + ", ".join(self.dropped))
        lines.append("Note: R-squared values are descriptive (squared correlations on the original data).")
        text = "\n".join(lines)
        return Summary(text, self.to_frame())

    def __repr__(self) -> str:
        return f"<XTGLS2Results {self.model}: {self.nobs} obs, {self.n_groups} groups>"
