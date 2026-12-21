"""Independent, deliberately simple (per-panel, dense) implementation of the unstructured-Omega estimators.

Used only to test the vectorised engine; it follows the formulas of the generalized-formula note:
y0_i = T_i y_i, X0_i = T_i X_i (T_i = I, Helmert H_i or first differences D_i),
Omega_i = S_i Omega S_i', pairwise Omega[t,s] = sum_i s_it s_is u_it u_is / N_ts.
"""
import numpy as np


def helmert(T):
    H = np.zeros((T - 1, T))
    for r in range(1, T):
        H[r - 1, :r] = 1 / np.sqrt(r * (r + 1))
        H[r - 1, r] = -r / np.sqrt(r * (r + 1))
    return H


def _re_first(units, T, tcol):
    # Swamy-Arora as xtreg, re; units: list of (t_idx, X (with const last), y)
    N = len(units)
    nn = sum(len(u[2]) for u in units)
    Xw, yw, Xb, yb, Ti = [], [], [], [], []
    for t, X, y in units:
        Xw.append(X[:, :-1] - X[:, :-1].mean(0)); yw.append(y - y.mean())
        Xb.append(X.mean(0)); yb.append(y.mean()); Ti.append(len(y))
    Xw = np.vstack(Xw); yw = np.concatenate(yw); Xb = np.array(Xb); yb = np.array(yb); Ti = np.array(Ti)
    keep = (Xw ** 2).sum(0) > 1e-20
    Xw = Xw[:, keep]
    bw = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    se2 = ((yw - Xw @ bw) ** 2).sum() / (nn - N - Xw.shape[1])
    bb = np.linalg.lstsq(Xb, yb, rcond=None)[0]
    sB2 = ((yb - Xb @ bb) ** 2).sum() / (N - np.linalg.matrix_rank(Xb))
    Tbar = Ti[0] if Ti.min() == Ti.max() else N / (1 / Ti).sum()
    su2 = max(0.0, sB2 - se2 / Tbar)
    th = 1 - np.sqrt(se2 / (se2 + Ti * su2)) if su2 > 0 else np.zeros(N)
    Xq = np.vstack([units[i][1] - th[i] * Xb[i] for i in range(N)])
    yq = np.concatenate([units[i][2] - th[i] * yb[i] for i in range(N)])
    b = np.linalg.solve(Xq.T @ Xq, Xq.T @ yq)
    return b


def ref_fit(df, model, xcols, ycol="y", ivar="id", tvar="year", robust=True, igls=False, maxit=300, tol=1e-7):
    tg = np.sort(df[tvar].unique())
    T = len(tg)
    pos = {v: i for i, v in enumerate(tg)}
    units = []
    for _, g in df.groupby(ivar):
        g = g.sort_values(tvar)
        t = np.array([pos[v] for v in g[tvar]])
        X = g[xcols].to_numpy(float)
        if model in ("pgls", "regls"):
            X = np.column_stack([X, np.ones(len(g))])
        units.append((t, X, g[ycol].to_numpy(float)))
    # transformed data per unit: (rows' period index in the Omega grid, X0, y0, D (maps grid -> rows))
    data = []
    if model in ("pgls", "regls"):
        To = T
        for t, X, y in units:
            S = np.zeros((len(t), T)); S[np.arange(len(t)), t] = 1
            data.append((S, X, y))
    elif model == "fegls":
        To = T - 1
        Hf = helmert(T)
        for t, X, y in units:
            n = len(t)
            if n < 2:
                continue
            S = np.zeros((n, T)); S[np.arange(n), t] = 1
            A = helmert(n)
            data.append((A @ S @ Hf.T, A @ X, A @ y))
    else:
        # first differences over calendar-adjacent observed pairs; columns = end periods
        cols = sorted({int(t[j]) for t, X, y in units for j in range(1, len(t)) if t[j] - t[j - 1] == 1 and tg[t[j]] - tg[t[j - 1]] == 1})
        cmap = {c: i for i, c in enumerate(cols)}
        To = len(cols)
        for t, X, y in units:
            rows = [j for j in range(1, len(t)) if t[j] - t[j - 1] == 1 and tg[t[j]] - tg[t[j - 1]] == 1]
            if not rows:
                continue
            S = np.zeros((len(rows), To))
            dX = np.zeros((len(rows), X.shape[1])); dy = np.zeros(len(rows))
            for r, j in enumerate(rows):
                S[r, cmap[int(t[j])]] = 1; dX[r] = X[j] - X[j - 1]; dy[r] = y[j] - y[j - 1]
            data.append((S, dX, dy))
    N = len(data)
    nobs = sum(len(d[2]) for d in data)
    k = data[0][1].shape[1]
    # first step
    if model == "regls":
        b = _re_first(units, T, None)
        u = [y - X @ b for S, X, y in data]
    else:
        Xa = np.vstack([d[1] for d in data]); ya = np.concatenate([d[2] for d in data])
        b = np.linalg.solve(Xa.T @ Xa, Xa.T @ ya)
        u = [y - X @ b for S, X, y in data]
    it, diff = 0, tol + 1
    while it < maxit and diff > tol:
        if not igls:
            diff = 0
        if model == "fegls":
            M = np.zeros((To * To, To * To)); R = np.zeros((To, To))
            for (S, X, y), ui in zip(data, u):
                P = S.T @ S
                M += np.kron(P, P); R += S.T @ np.outer(ui, ui) @ S
            Om = np.linalg.solve(M, R.reshape(-1, order="F")).reshape((To, To), order="F")
        else:
            num = np.zeros((To, To)); den = np.zeros((To, To))
            for (S, X, y), ui in zip(data, u):
                e = S.T @ ui; m = S.T @ np.ones(len(ui))
                num += np.outer(e, e); den += np.outer(m, m)
            Om = num / den
        Om = 0.5 * (Om + Om.T)
        W = [np.linalg.inv(S @ Om @ S.T) for S, X, y in data]
        A = sum(X.T @ w @ X for (S, X, y), w in zip(data, W))
        bn = np.linalg.solve(A, sum(X.T @ w @ y for (S, X, y), w in zip(data, W)))
        if it > 0:
            diff = np.max(np.abs(bn - b) / (np.abs(b) + 1))
        b = bn
        u = [y - X @ b for S, X, y in data]
        it += 1
    Ainv = np.linalg.inv(A)
    sc = np.array([X.T @ w @ ui for (S, X, y), w, ui in zip(data, W, u)])
    V = (N / (N - 1)) * Ainv @ (sc.T @ sc) @ Ainv if robust else Ainv
    return dict(b=b, V=V, nobs=nobs, N=N, iterations=it)
