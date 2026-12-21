"""Shared helpers for the test-suite (simulated panels, a tiny raises() that works without pytest)."""
import numpy as np
import pandas as pd


def make_panel(seed=0, N=140, T=6, kind="bal", lam=0.5, calgap=False, noise=0.6, mu_sd=1.3, xcorr=0.5):
    """Panel with an AR(1) error, a unit effect and regressors correlated with it.

    kind: 'bal' (balanced), 'contig' (each panel one run of consecutive periods), 'holes' (random gaps).
    """
    rng = np.random.default_rng(seed)
    years = [2000, 2001, 2002, 2004, 2005, 2006][:T] if calgap else list(range(2000, 2000 + T))
    rows = []
    for i in range(N):
        mu = rng.normal() * mu_sd
        e = rng.normal() * noise / np.sqrt(1 - lam ** 2)
        a, b = 0, T
        if kind == "contig":
            a, b = rng.integers(0, 2), T - rng.integers(0, 2)
        for j, t in enumerate(years):
            if j > 0:
                e = lam * e + rng.normal() * noise
            if kind == "holes" and rng.uniform() < 0.2:
                continue
            if kind == "contig" and not (a <= j < b):
                continue
            k = rng.normal() + xcorr * mu
            w = rng.normal()
            rows.append((i, t, k, w, 1.0 + 0.7 * k - 0.4 * w + mu + e, 1 + (i % 7), 1 + (i % 12) // 4))
    df = pd.DataFrame(rows, columns=["id", "year", "k", "w", "y", "ind", "grp"])
    df["wgt"] = 0.5 + (df["id"] % 5) / 3.0
    return df


def raises(exc, fn, *args, **kwargs):
    """Return the message of the exception raised by fn (fails if none is raised)."""
    try:
        fn(*args, **kwargs)
    except exc as e:  # noqa: BLE001
        return str(e)
    raise AssertionError(f"{exc.__name__} not raised")


def close(a, b, tol=1e-8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(np.abs(a - b) <= tol * (1.0 + np.abs(b))))
