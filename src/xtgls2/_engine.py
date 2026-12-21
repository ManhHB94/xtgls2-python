"""Numerical engine of xtgls2: general GLS for large-N, fixed-T panels.

All formulas follow the Stata command ``xtgls2`` (version 3.0): pairwise (unstructured) or
AR(1) error covariance matrix, unbalanced panels through observation patterns, Helmert
transformation for fixed effects, calendar first differences for the FD estimator.

Data layout: panels in rows, the T distinct time values of the estimation sample in columns
(zero-filled where a panel is not observed, ``M`` is the observed-cell indicator).
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-8


class XTGLS2Error(ValueError):
    """Raised when the estimation cannot be carried out (message follows the Stata command)."""


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
_HELMERT_CACHE: dict = {}


def helmert(T: int) -> np.ndarray:
    """(T-1) x T Helmert matrix: orthonormal rows, annihilates the constant vector."""
    if T not in _HELMERT_CACHE:
        H = np.zeros((T - 1, T))
        for r in range(1, T):
            H[r - 1, :r] = 1.0 / np.sqrt(r * (r + 1))
            H[r - 1, r] = -r / np.sqrt(r * (r + 1))
        _HELMERT_CACHE[T] = H
    return _HELMERT_CACHE[T]


def keep_columns(Xs: np.ndarray, Xraw: np.ndarray) -> np.ndarray:
    """Columns that are neither (numerically) constant after the transformation nor collinear.

    ``Xs`` is the transformed regressor matrix (rows stacked), ``Xraw`` the untransformed one;
    a column whose transformed sum of squares is below 1e-24 of the raw one is dropped; then a
    sequential pivot on the correlation-scaled Gram matrix drops linearly dependent columns.
    """
    ssr = (Xraw ** 2).sum(0)
    sst = (Xs ** 2).sum(0)
    keep = (sst > 1e-24 * ssr) & (ssr > 0)
    ix = np.flatnonzero(keep)
    if ix.size == 0:
        return keep
    G = Xs[:, ix].T @ Xs[:, ix]
    d = np.sqrt(np.diag(G))
    Gs = G / np.outer(d, d)
    chosen: list[int] = []
    for j in range(ix.size):
        if not chosen:
            piv = 1.0
        else:
            S = Gs[np.ix_(chosen, chosen)]
            piv = 1.0 - Gs[chosen, j] @ np.linalg.solve(S, Gs[chosen, j])
        if piv > 1e-10:
            chosen.append(j)
        else:
            keep[ix[j]] = False
    return keep


def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def _is_pd(S: np.ndarray) -> bool:
    try:
        ev = np.linalg.eigvalsh(S)
    except np.linalg.LinAlgError:
        return False
    return bool(ev.min() > 1e-10 * max(ev.max(), 0.0)) and ev.max() > 0


def _patterns(mask: np.ndarray):
    """Group the panels by their pattern of observed cells."""
    uniq, inv = np.unique(mask.astype(np.uint8), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return [(uniq[i].astype(bool), np.flatnonzero(inv == i)) for i in range(uniq.shape[0])]


def pdfix(Om: np.ndarray, floor: float):
    """Raise the eigenvalues of Omega below floor * max|eigenvalue| to that floor."""
    lam, V = np.linalg.eigh(_sym(Om))
    lmin = float(lam.min())
    fl = floor * np.max(np.abs(lam))
    lam = np.where(lam < fl, fl, lam)
    return _sym((V * lam) @ V.T), lmin


# ---------------------------------------------------------------------------------------------
# AR(1) building blocks
# ---------------------------------------------------------------------------------------------
def gamma_ar1(lam: float, Lg: np.ndarray) -> np.ndarray:
    """Stationary AR(1) autocovariance with unit innovation variance: lam^h / (1 - lam^2)."""
    P = np.where(Lg == 0, 1.0, np.abs(lam) ** Lg * np.where((lam < 0) & (np.round(Lg) % 2 == 1), -1.0, 1.0))
    return P / (1.0 - lam ** 2)


def _gmat(lam: float, Lg: np.ndarray) -> np.ndarray:
    """G[t,s] such that H Gamma H' = -H G H' (valid for lam in (-1, 1]); G = (1 - lam^h)/(1 - lam^2)."""
    h = Lg
    if abs(lam - 1.0) < 1e-14:
        return h / 2.0
    P = np.where(h == 0, 1.0, np.abs(lam) ** h * np.where((lam < 0) & (np.round(h) % 2 == 1), -1.0, 1.0))
    return (1.0 - P) / (1.0 - lam ** 2)


def ar1_omega(model: int, lam: float, Lg: np.ndarray, A: np.ndarray | None) -> np.ndarray:
    """Omega with sigma_eta^2 = 1 (pgls, regls: Gamma; fegls, fdgls: -A G A')."""
    if model <= 2:
        return gamma_ar1(lam, Lg)
    return _sym(-A @ _gmat(lam, Lg) @ A.T)


def lam_ac(U, Mf, adjc):
    Pm = Mf[:, 1:] * Mf[:, :-1] * adjc[None, :]
    den = (Pm * U[:, :-1] ** 2).sum()
    if den <= 0:
        return np.nan, 0
    return (Pm * U[:, 1:] * U[:, :-1]).sum() / den, int(Pm.sum())


def diff_residuals(U, Mf, adjc):
    Dm = (Mf[:, 1:] * Mf[:, :-1]) * adjc[None, :]
    return (U[:, 1:] - U[:, :-1]) * Dm, Dm


def lam_fdbc(Du, Dm):
    Pm = Dm[:, 1:] * Dm[:, :-1]
    den = (Pm * Du[:, :-1] ** 2).sum()
    if den <= 0:
        return np.nan, 0
    return 2.0 * (Pm * Du[:, 1:] * Du[:, :-1]).sum() / den + 1.0, int(Pm.sum())


def lam_bl(U, Mf, Lg):
    S = U.T @ U
    Nn = Mf.T @ Mf
    q = []
    for s in range(3):
        sel = np.abs(Lg - s) < 1e-8
        d = (Nn * sel).sum()
        if d <= 0:
            return np.nan, 0
        q.append((S * sel).sum() / d)
    if q[0] - q[1] == 0:
        return np.nan, 0
    return (q[1] - q[2]) / (q[0] - q[1]), int((Nn * (np.abs(Lg - 1) < 1e-8)).sum() / 2)


def fd_ols_residuals(Xw, yw, M, adjc, slp):
    """OLS on the calendar first differences (slope columns); residuals on the (N, T-1) grid."""
    Dm = M[:, 1:] & M[:, :-1] & adjc[None, :]
    dY = (yw[:, 1:] - yw[:, :-1]) * Dm
    dX = (Xw[:, 1:, :] - Xw[:, :-1, :]) * Dm[:, :, None]
    if len(slp) == 0:
        return dY, Dm.astype(float)
    Xraw = Xw[:, :, slp].reshape(-1, len(slp))
    Xd = dX[:, :, slp].reshape(-1, len(slp))
    yd = dY.reshape(-1)
    kp = keep_columns(Xd, Xraw)
    Xk = Xd[:, kp]
    du = yd - Xk @ np.linalg.solve(Xk.T @ Xk, Xk.T @ yd) if Xk.shape[1] else yd
    return du.reshape(dY.shape) * Dm, Dm.astype(float)


def contiguous(Mf, adjc):
    """True if every panel is observed over a single run of calendar-consecutive periods."""
    N, T = Mf.shape
    Pm = np.zeros((N, T))
    Pm[:, 1:] = Mf[:, 1:] * Mf[:, :-1] * adjc[None, :]
    return bool(np.all((Mf * (1.0 - Pm)).sum(1) == 1))


def _pw_apply(V, Mf, adjc, lam):
    """Prais-Winsten transform on runs of calendar-consecutive observed periods."""
    N, T = V.shape
    Pm = np.zeros((N, T))
    Pm[:, 1:] = Mf[:, 1:] * Mf[:, :-1] * adjc[None, :]
    St = Mf * (1.0 - Pm)
    Vp = np.zeros((N, T))
    Vp[:, 1:] = V[:, :-1]
    return St * np.sqrt(1.0 - lam ** 2) * V + Pm * (V - lam * Vp), St


def re_pw(U, Mf, adjc, lam, kre):
    """Prais-Winsten ANOVA for (sigma_eta^2, sigma_mu^2) given lambda (panels without gaps)."""
    N, T = U.shape
    Us, St = _pw_apply(U, Mf, adjc, lam)
    Ti = Mf.sum(1)
    alpha = np.sqrt((1.0 + lam) / (1.0 - lam))
    d2 = alpha ** 2 + (Ti - 1)
    f = (alpha * (St * Us).sum(1) + ((Mf - St) * Us).sum(1)) / d2
    ss = (St * (Us - alpha * f[:, None]) ** 2).sum() + ((Mf - St) * (Us - f[:, None]) ** 2).sum()
    den = (Ti - 1).sum() - kre
    if den <= 0:
        raise XTGLS2Error("regls with cov(ar1): not enough degrees of freedom for the variance components")
    s2 = ss / den
    su2 = max(0.0, ((d2 * f ** 2).sum() - N * s2) / ((1.0 - lam) ** 2 * d2.sum()))
    return s2, su2


def re_wls(U, Mf, Lg, lam):
    """Weighted least squares of the pairwise autocovariances on (1, lam^h): panels with gaps."""
    N, T = U.shape
    S = U.T @ U
    Nn = Mf.T @ Mf
    Up = np.arange(T)[:, None] <= np.arange(T)[None, :]
    W = Nn * Up
    Z = gamma_ar1(lam, Lg) * (1.0 - lam ** 2)
    Y = S / np.where(Nn > 0, Nn, 1.0)
    a11 = W.sum()
    a12 = (W * Z).sum()
    a22 = (W * Z ** 2).sum()
    b1 = (W * Y).sum()
    b2 = (W * Z * Y).sum()
    d = a11 * a22 - a12 ** 2
    su2 = (a22 * b1 - a12 * b2) / d
    se = (a11 * b2 - a12 * b1) / d
    if su2 < 0:
        su2 = 0.0
        se = b2 / a22
    if se <= 0:
        raise XTGLS2Error("regls with cov(ar1): the variance of the idiosyncratic error is not positive")
    return se * (1.0 - lam ** 2), su2


def re_first_step(Y, X, M, cpos):
    """One-way random effects (Swamy-Arora, as xtreg, re): residuals and variance components."""
    N, T, k = X.shape
    Mf = M.astype(float)
    Ti = Mf.sum(1)
    nn = Ti.sum()
    yb = (Y * Mf).sum(1) / Ti
    Xb = (X * Mf[:, :, None]).sum(1) / Ti[:, None]
    ix = [j for j in range(k) if j != cpos]
    ywd = ((Y - yb[:, None]) * Mf).reshape(-1)
    if ix:
        Xwd = np.stack([((X[:, :, j] - Xb[:, [j]]) * Mf).reshape(-1) for j in ix], 1)
        Xr = np.stack([(X[:, :, j] * Mf).reshape(-1) for j in ix], 1)
        kp = keep_columns(Xwd, Xr)
        Xwd = Xwd[:, kp]
    else:
        Xwd = np.zeros((ywd.size, 0))
    if Xwd.shape[1]:
        bw = np.linalg.lstsq(Xwd, ywd, rcond=None)[0]
        rssw = float(((ywd - Xwd @ bw) ** 2).sum())
    else:
        rssw = float((ywd ** 2).sum())
    Kw = Xwd.shape[1]
    if nn - N - Kw <= 0:
        raise XTGLS2Error("regls: not enough degrees of freedom to estimate the variance components")
    se2 = rssw / (nn - N - Kw)
    bb = np.linalg.lstsq(Xb, yb, rcond=None)[0]
    rssb = float(((yb - Xb @ bb) ** 2).sum())
    Kb = int(np.linalg.matrix_rank(Xb))
    if N - Kb <= 0:
        raise XTGLS2Error("regls: not enough panels to estimate the between regression")
    sB2 = rssb / (N - Kb)
    Tbar = Ti[0] if Ti.min() == Ti.max() else N / (1.0 / Ti).sum()
    su2 = max(0.0, sB2 - se2 / Tbar)
    th = 1.0 - np.sqrt(se2 / (se2 + Ti * su2)) if su2 > 0 else np.zeros(N)
    yq = (Y - th[:, None] * yb[:, None]) * Mf
    Xq = (X - th[:, None, None] * Xb[:, None, :]) * Mf[:, :, None]
    Xq2 = Xq.reshape(-1, k)
    b = np.linalg.solve(Xq2.T @ Xq2, Xq2.T @ yq.reshape(-1))
    return (Y - X @ b) * Mf, b, se2, su2, th


def r2_corr(a, b, w):
    sw = w.sum()
    ma = (w * a).sum() / sw
    mb = (w * b).sum() / sw
    cab = (w * (a - ma) * (b - mb)).sum()
    vaa = (w * (a - ma) ** 2).sum()
    vbb = (w * (b - mb) ** 2).sum()
    if vaa <= 0 or vbb <= 0:
        return np.nan
    return float(cab ** 2 / (vaa * vbb))


def rsq(Y, xb, wn, M):
    """Descriptive R-squared (overall, within, between): squared weighted correlations."""
    Mf = M.astype(float)
    wk = wn * Mf
    Ti = Mf.sum(1)

    def dm(V):
        mu = (V * Mf).sum(1) / Ti
        return (V - mu[:, None]) * Mf

    r2o = r2_corr((Y * Mf).ravel(), (xb * Mf).ravel(), wk.ravel())
    r2w = r2_corr(dm(Y).ravel(), dm(xb).ravel(), wk.ravel())
    yb = (Y * Mf).sum(1) / Ti
    xbm = (xb * Mf).sum(1) / Ti
    wm = wk.sum(1) / Ti
    r2b = r2_corr(yb, xbm, wm)
    return r2o, r2w, r2b


# ---------------------------------------------------------------------------------------------
# the estimation itself
# ---------------------------------------------------------------------------------------------
def _grid(uid, tval, tdelta):
    units, uix = np.unique(uid, return_inverse=True)
    tg, tix = np.unique(tval, return_inverse=True)
    uix = np.asarray(uix).ravel()
    tix = np.asarray(tix).ravel()
    N, T = len(units), len(tg)
    M = np.zeros((N, T), dtype=bool)
    M[uix, tix] = True
    if int(M.sum()) != len(uid):
        raise XTGLS2Error("repeated time values within panel")
    adjc = np.abs(np.diff(tg) / tdelta - 1.0) < _EPS
    return units, uix, tg, tix, M, adjc


def fit_engine(y, X, uid, tval, *, model, cpos, w=None, clid=None, igls=False, robust=False, nmk=False,
               ar1=False, lamest=None, lam=None, lamcap=0.99, nopdfix=False, pdfloor=0.01,
               maxit=300, tol=1e-7, tdelta=1.0):
    """Estimate one of pgls (1), regls (2), fegls (3), fdgls (4).

    Parameters follow the Stata command; arrays are the estimation-sample rows (no missing
    values).  ``cpos`` is the column index of the constant in ``X`` (or None).
    Returns a dictionary with all estimation results.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    uid = np.asarray(uid)
    tval = np.asarray(tval, float)
    n, k0 = X.shape
    lamest_code = {None: 0, "ac": 1, "fdbc": 2, "bl": 3}[lamest]

    # ----- panels with nothing to contribute (fegls: one observation; fdgls: no first difference)
    rows = np.arange(n)
    nsing = 0
    while True:
        units, uix, tg, tix, M, adjc = _grid(uid[rows], tval[rows], tdelta)
        if model == 3:
            bad = M.sum(1) < 2
        elif model == 4:
            bad = ~(M[:, 1:] & M[:, :-1] & adjc[None, :]).any(1)
        else:
            bad = np.zeros(len(units), dtype=bool)
        if not bad.any():
            break
        nsing += int(bad.sum())
        rows = rows[~np.isin(uid[rows], units[bad])]
        if rows.size == 0:
            raise XTGLS2Error("no observations left after dropping the panels without usable observations")
    N, T = M.shape
    Mf = M.astype(float)
    Lg = np.abs(tg[:, None] - tg[None, :]) / tdelta
    tgap = bool((~adjc).any())

    # ----- weights: normalised to mean one, data multiplied by sqrt(weight)
    if w is not None:
        wv = np.asarray(w, float)[rows]
        wmean = float(wv.mean())
        wn_rows = wv / wmean
        wmin = np.full(N, np.inf)
        wmax = np.full(N, -np.inf)
        np.minimum.at(wmin, uix, wv)
        np.maximum.at(wmax, uix, wv)
        wvary = bool(np.any(wmax - wmin > 1e-12 * np.maximum(1.0, np.abs(wmax))))
    else:
        wmean, wvary = 1.0, False
        wn_rows = np.ones(rows.size)
    sw_rows = np.sqrt(wn_rows)

    Xg = np.zeros((N, T, k0))
    Xg[uix, tix, :] = X[rows]
    yg = np.zeros((N, T))
    yg[uix, tix] = y[rows]
    swg = np.zeros((N, T))
    swg[uix, tix] = sw_rows
    wng = np.zeros((N, T))
    wng[uix, tix] = wn_rows
    Xw = Xg * swg[:, :, None]
    yw = yg * swg

    # ----- transformation of the model
    A = None
    Hf = None
    kc = None
    if model in (1, 2):
        Xs, ys, ms, To = Xw, yw, M, T
    elif model == 3:
        Ti = Mf.sum(1)
        Xd = (Xw - (Xw.sum(1) / Ti[:, None])[:, None, :]) * Mf[:, :, None]
        yd = (yw - (yw.sum(1) / Ti)[:, None]) * Mf
        Hf = helmert(T)
        Xs = np.einsum("rt,ntk->nrk", Hf, Xd)
        ys = yd @ Hf.T
        To = T - 1
        ms = np.ones((N, To), dtype=bool)
        A = Hf
    else:
        Dm_all = M[:, 1:] & M[:, :-1] & adjc[None, :]
        kc = Dm_all.any(0)
        dX = (Xw[:, 1:, :] - Xw[:, :-1, :])[:, kc, :] * Dm_all[:, kc, None]
        dy = (yw[:, 1:] - yw[:, :-1])[:, kc] * Dm_all[:, kc]
        Xs, ys, ms = dX, dy, Dm_all[:, kc]
        To = int(kc.sum())
        Afull = np.zeros((T - 1, T))
        Afull[np.arange(T - 1), np.arange(T - 1)] = -1.0
        Afull[np.arange(T - 1), np.arange(1, T)] = 1.0
        A = Afull[kc]
        tdiff = tg[1:][kc]

    keep = keep_columns(Xs.reshape(-1, k0), Xw.reshape(-1, k0))
    if not keep.any():
        raise XTGLS2Error("no regressor left after removing collinear variables")
    Xs, Xw, Xg = Xs[:, :, keep], Xw[:, :, keep], Xg[:, :, keep]
    k = int(keep.sum())
    cposk = None
    if cpos is not None and keep[cpos]:
        cposk = int(keep[:cpos].sum())
    slp = [j for j in range(k) if j != cposk]

    msf = ms.astype(float)
    unbal = (not M.all()) if model <= 3 else (not ms.all())
    nobs = int(M.sum()) if model == 3 else int(ms.sum())
    kk = k if nmk else 0
    pats = _patterns(M if model == 3 else ms)
    nO = To
    if not ar1 and not unbal and model != 2 and N < To:
        raise XTGLS2Error("Omega is singular: it needs at least as many panels as time periods used")

    # ----- weights of the GLS step (inverse of the pattern sub-matrices of Omega)
    def build_weights(Om):
        Gs, fail = [], False
        for mask, idx in pats:
            o = np.flatnonzero(mask)
            if model == 3:
                nobsp = o.size
                if nobsp == T:
                    S, D = Om, None
                else:
                    D = helmert(nobsp) @ np.eye(T)[o] @ Hf.T
                    S = D @ Om @ D.T
            else:
                S, D = Om[np.ix_(o, o)], None
            ok = _is_pd(S)
            fail = fail or not ok
            try:
                Si = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                Si = np.linalg.pinv(S)
                fail = True
            if model == 3:
                Gp = Si if D is None else D.T @ Si @ D
            else:
                Gp = np.zeros((To, To))
                Gp[np.ix_(o, o)] = Si
            Gs.append(_sym(Gp))
        return Gs, fail

    def gls_step(Gs):
        Am = np.zeros((k, k))
        cv = np.zeros(k)
        for (mask, idx), G in zip(pats, Gs):
            Xp = Xs[idx]
            GX = np.einsum("rs,msk->mrk", G, Xp)
            Am += np.einsum("mrk,mrl->kl", Xp, GX)
            cv += np.einsum("mrk,mr->k", GX, ys[idx])
        return Am, cv

    def apply_weights(u, Gs):
        Wu = np.zeros_like(u)
        for (mask, idx), G in zip(pats, Gs):
            Wu[idx] = u[idx] @ G
        return Wu

    # ----- unstructured Omega
    if model == 3 and unbal and not ar1:
        Mk = np.zeros((nO * nO, nO * nO))
        for mask, idx in pats:
            o = np.flatnonzero(mask)
            if o.size == T:
                P = np.eye(nO)
            else:
                D = helmert(o.size) @ np.eye(T)[o] @ Hf.T
                P = D.T @ D
            Mk += idx.size * np.kron(P, P)
        if np.linalg.cond(Mk) > 1e12:
            raise XTGLS2Error("Omega of the fegls model is not identified by the observation patterns of this panel")

    def omega_unstructured(u):
        if not unbal:
            return _sym(u.T @ u / N)
        if model == 3:
            R = u.T @ u
            sol = np.linalg.solve(Mk, R.reshape(-1, order="F"))
            return _sym(sol.reshape((nO, nO), order="F"))
        num = u.T @ u
        den = msf.T @ msf
        if (den < 1).any():
            raise XTGLS2Error("Omega cannot be estimated: for some pair of periods no panel is observed in both")
        return _sym(num / den)

    # ----- first step
    sige_sa = sigu_sa = None
    if model == 2:
        ul0, b0, se2_sa, su2_sa, theta = re_first_step(yg, Xg, M, cposk)
        u = ul0.copy()
        sige_sa, sigu_sa = float(np.sqrt(se2_sa)), float(np.sqrt(su2_sa))
        th_min, th_avg, th_max = float(theta.min()), float(theta.mean()), float(theta.max())
    else:
        Xs2 = Xs.reshape(-1, k)
        b0 = np.linalg.solve(Xs2.T @ Xs2, Xs2.T @ ys.reshape(-1))
        u = (ys - Xs @ b0) * msf
        ul0 = u.copy()
        th_min = th_avg = th_max = None
    bprev = b0

    Du0 = Dm0 = None
    contig = False
    if ar1:
        if lam is None:
            if lamest_code == 2 and model in (2, 3):
                Du0, Dm0 = fd_ols_residuals(Xw, yw, M, adjc, slp)
            elif lamest_code == 2 and model == 4:
                Du0, Dm0 = u.copy(), msf
        if model == 2:
            contig = contiguous(Mf, adjc)
    kre = kk

    # ----- (iterated) GLS
    it, diff = 0, tol + 1.0
    nfix, mineig0 = 0, None
    lam_raw = lam_used = np.nan
    lam_capped = False
    ntri = 0
    s2eta = su2 = np.nan
    Gs = None
    nmax_guard = maxit
    while it < maxit and diff > tol:
        if not igls:
            diff = 0.0
        if ar1:
            if lam is not None:
                lam_raw = float(lam)
            else:
                if it == 0:
                    ul, Du, Dm = ul0, Du0, Dm0
                elif model == 3:
                    ul = (yw - Xw @ bprev) * Mf
                    Du, Dm = diff_residuals(ul, Mf, adjc)
                elif model == 4:
                    ul, Du, Dm = None, u, msf
                else:
                    ul = u
                    Du, Dm = diff_residuals(ul, Mf, adjc) if lamest_code == 2 else (None, None)
                if lamest_code == 1:
                    lam_raw, ntri = lam_ac(ul, Mf, adjc)
                elif lamest_code == 3:
                    lam_raw, ntri = lam_bl(ul, Mf, Lg)
                else:
                    lam_raw, ntri = lam_fdbc(Du, Dm)
                if not np.isfinite(lam_raw):
                    raise XTGLS2Error("lambda cannot be estimated: not enough calendar-adjacent observations in the panels")
            rlo, rhi = -lamcap, (lamcap if model <= 2 else 1.0)
            lam_capped = bool(lam_raw < rlo or lam_raw > rhi)
            lam_used = float(min(max(lam_raw, rlo), rhi))
            if lam_used < 0 and not np.all(np.abs(Lg - np.round(Lg)) < 1e-8):
                raise XTGLS2Error("negative lambda is not defined when periods are not equally spaced")
            if model == 2:
                if contig:
                    if it == 0:
                        Xp = np.stack([_pw_apply(Xg[:, :, j] * 1.0, Mf, adjc, lam_used)[0] for j in range(k)], 2)
                        yp = _pw_apply(yg, Mf, adjc, lam_used)[0]
                        Xp2 = Xp.reshape(-1, k)
                        bpw = np.linalg.solve(Xp2.T @ Xp2, Xp2.T @ yp.reshape(-1))
                        ulc = (yg - Xg @ bpw) * Mf
                    else:
                        ulc = u
                    s2eta, su2 = re_pw(ulc, Mf, adjc, lam_used, kre)
                else:
                    ulc = ul0 if it == 0 else u
                    s2eta, su2 = re_wls(ulc, Mf, Lg, lam_used)
                Om = su2 * np.ones((T, T)) + s2eta * gamma_ar1(lam_used, Lg)
            else:
                Om = ar1_omega(model, lam_used, Lg, A)
            Om = _sym(Om)
            Gs, fail = build_weights(Om)
            if fail:
                raise XTGLS2Error("the AR(1) error covariance matrix is singular; check lambda")
        else:
            Om = omega_unstructured(u)
            Gs, fail = build_weights(Om)
            if fail:
                lmin = float(np.linalg.eigvalsh(Om).min())
                if unbal and not nopdfix:
                    Om, lmin = pdfix(Om, pdfloor)
                    nfix += 1
                    if mineig0 is None:
                        mineig0 = lmin
                    Gs, fail = build_weights(Om)
                elif unbal:
                    raise XTGLS2Error(
                        "Omega is not positive definite for some observation pattern (smallest eigenvalue "
                        f"{lmin:.6g}); remove nopdfix to repair it")
                else:
                    raise XTGLS2Error("Omega is singular: it needs at least as many panels as time periods used")
        Am, cv = gls_step(Gs)
        try:
            Ainv = np.linalg.inv(Am)
        except np.linalg.LinAlgError:
            raise XTGLS2Error("the matrix X'inv(Omega)X is singular")
        b = Ainv @ cv
        if it > 0:
            diff = float(np.max(np.abs(b - bprev) / (np.abs(bprev) + 1.0)))
        u = (ys - Xs @ b) * msf
        bprev = b.copy()
        it += 1
    converged = bool(diff <= tol)

    # ----- AR(1): scale parameter and scaling of Omega
    sige = sigu = np.nan
    if ar1:
        if model != 2:
            dfs = (nobs - N - kk) if model == 3 else (nobs - kk)
            if dfs <= 0:
                raise XTGLS2Error("not enough degrees of freedom to estimate sigma_eta^2")
            Wu0 = apply_weights(u, Gs)
            s2eta = float((u * Wu0).sum() / dfs)
            Gs = [g / s2eta for g in Gs]
            Ainv = Ainv * s2eta
            Om = Om * s2eta
        sige = float(np.sqrt(s2eta / (1.0 - lam_used ** 2)))
        sigu = float(np.sqrt(su2)) if model == 2 else np.nan
    elif model == 2:
        sige, sigu = sige_sa, sigu_sa

    # ----- scores, clusters and variance
    Wu = apply_weights(u, Gs)
    Sc = np.einsum("ntk,nt->nk", Xs, Wu)
    if clid is not None:
        cl_rows = np.asarray(clid)[rows]
        first = np.full(N, -1)
        first[uix[::-1]] = np.arange(rows.size)[::-1]
        cl_unit = cl_rows[first]
        if np.any(cl_rows != cl_unit[uix]):
            raise XTGLS2Error("cluster variable must be constant within panel")
        cu, cinv = np.unique(cl_unit, return_inverse=True)
        cinv = np.asarray(cinv).ravel()
        nC = len(cu)
        Scc = np.zeros((nC, k))
        np.add.at(Scc, cinv, Sc)
    else:
        nC = N
        Scc = Sc
    if robust:
        if nC < 2:
            raise XTGLS2Error("robust standard errors need at least two clusters")
        Bm = Scc.T @ Scc
        adj = nC / (nC - 1.0)
        if nmk:
            adj *= (nobs - 1.0) / (nobs - k)
        V = adj * Ainv @ Bm @ Ainv
    else:
        V = Ainv * (nobs / (nobs - k) if (nmk and not ar1) else 1.0)
    V = _sym(V)

    # ----- Wald test of the slopes, small-sample statistics (cov(ar1) with nmk)
    sl = np.array([j != cposk for j in range(k)])
    chi2, dfm = np.nan, 0
    if sl.any():
        Vs = V[np.ix_(sl, sl)]
        bs = b[sl]
        dfm = int(np.linalg.matrix_rank(Vs))
        chi2 = float(bs @ np.linalg.pinv(Vs) @ bs)
    tmode = bool(ar1 and nmk)
    dfr = np.nan
    if tmode:
        dfr = float(nC - 1) if robust else float((nobs - N - k) if model == 3 else (nobs - k))

    # ----- fit, residuals on the original scale, descriptive R-squared
    xb_g = np.einsum("ntk,k->nt", Xg, b)
    r2o, r2w, r2b = rsq(yg, xb_g, wng, M)
    if model == 4:
        dxb = xb_g[:, 1:] - xb_g[:, :-1]
        dyg = yg[:, 1:] - yg[:, :-1]
        valid = M[:, 1:] & M[:, :-1] & adjc[None, :]
        ep = tix - 1
        okrow = (ep >= 0)
        okrow &= valid[uix, np.clip(ep, 0, T - 2)]
        fit_r = np.where(okrow, dxb[uix, np.clip(ep, 0, T - 2)], np.nan)
        res_r = np.where(okrow, (dyg - dxb)[uix, np.clip(ep, 0, T - 2)], np.nan)
        rows_used = rows[okrow]
        fit_rows, res_rows = fit_r[okrow], res_r[okrow]
    else:
        rows_used = rows
        fit_rows = xb_g[uix, tix]
        res_rows = (yg - xb_g)[uix, tix]

    # log likelihood (iterated GLS, balanced, unweighted, unstructured Omega)
    ll = n_ic = df_ic = np.nan
    ncv = (3 if model == 2 else 2) if ar1 else To * (To + 1) // 2
    if igls and (not unbal) and (w is None) and (not ar1):
        sign, lnd = np.linalg.slogdet(Om)
        qf = float((u * apply_weights(u, Gs)).sum())
        ll = -0.5 * (N * To * np.log(2 * np.pi) + N * lnd + qf)
        n_ic = N * To
        df_ic = ncv + k

    out = dict(
        b=b, V=V, Vmb=Ainv, keep=keep, k=k, cpos=cposk, nobs=nobs, N=N, T=T, To=To, nC=nC,
        units=units, rows_used=rows_used, fitted=fit_rows, resid=res_rows,
        Omega0=Om, Omega=(A.T @ Om @ A if model == 3 else Om), scores=Sc,
        chi2=chi2, df_m=dfm, tmode=tmode, df_r=dfr, ncv=ncv, df_pear=nobs - ncv - k,
        r2_o=r2o, r2_w=r2w, r2_b=r2b, iterations=it, converged=converged, diff=diff,
        omega_nfix=nfix, omega_mineig=mineig0, nsing=nsing, tgap=tgap, wmean=wmean, wvary=wvary,
        lam=lam_used if ar1 else np.nan, lam_raw=lam_raw if ar1 else np.nan, lam_capped=lam_capped if ar1 else False,
        ntri=ntri if ar1 else 0, sigma_e=sige, sigma_u=sigu, sigma_eta=float(np.sqrt(s2eta)) if ar1 else np.nan,
        theta_min=th_min, theta_avg=th_avg, theta_max=th_max,
        ll=ll, n_ic=n_ic, df_ic=df_ic, unbalanced=unbal, contiguous=contig,
        g_min=int(M.sum(1).min()), g_avg=float(M.sum(1).mean()), g_max=int(M.sum(1).max()),
        tdiff=(tdiff if model == 4 else None), Xs=Xs, ys=ys, Gs=Gs, pats=pats, uix=uix, tix=tix,
    )
    return out
