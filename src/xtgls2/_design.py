"""Stata-style variable lists: time-series operators (L., F., D., S.) and factor variables (i., c., #, ##)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_TS = re.compile(r"^([LFDS])(\d*)$")
_TSN = re.compile(r"^([LFDS])\((.+)\)$")
_IB = re.compile(r"^ib(\d+)$")


@dataclass
class DesignInfo:
    """What is needed to rebuild the design matrix on new data (predict)."""
    tokens: list
    levels: dict = field(default_factory=dict)      # (variable) -> sorted levels used by factor expansions
    has_factor: bool = False
    has_ts: bool = False


def _numlist(txt: str) -> list[int]:
    out: list[int] = []
    for part in txt.replace(",", " ").split():
        if "/" in part:
            a, b = part.split("/")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _lag(values: np.ndarray, uid: np.ndarray, tval: np.ndarray, lag: float, tdelta: float) -> np.ndarray:
    """value of the same panel ``lag`` periods earlier (calendar based; negative lag = lead)."""
    idx = pd.MultiIndex.from_arrays([uid, np.round(tval / tdelta, 8)])
    s = pd.Series(values, index=idx)
    tgt = pd.MultiIndex.from_arrays([uid, np.round(tval / tdelta - lag, 8)])
    return s.reindex(tgt).to_numpy()


def _fmt_level(v) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _apply_ts(values, ops, uid, tval, tdelta):
    """Apply a chain of time-series operators (innermost last) to one series; returns [(suffix, array)]."""
    results = [("", np.asarray(values, float))]
    for op in reversed(ops):
        m = _TS.match(op)
        mn = _TSN.match(op)
        if m:
            kind, num = m.group(1), m.group(2)
            if kind in "LF":
                lags = [int(num) if num else 1]
            else:
                lags = [int(num) if num else 1]
            numlist = None
        elif mn:
            kind = mn.group(1)
            lags = _numlist(mn.group(2))
            numlist = lags
        else:
            raise ValueError(f"unknown operator '{op}'")
        new = []
        for suffix, arr in results:
            for lg in lags:
                if kind == "L":
                    out = arr if lg == 0 else _lag(arr, uid, tval, lg, tdelta)
                    nm = ("" if lg == 0 else ("L." if lg == 1 else f"L{lg}.")) + suffix
                elif kind == "F":
                    out = arr if lg == 0 else _lag(arr, uid, tval, -lg, tdelta)
                    nm = ("" if lg == 0 else ("F." if lg == 1 else f"F{lg}.")) + suffix
                elif kind == "D":
                    out = arr.copy()
                    nm = suffix
                    for _ in range(lg if numlist is None and m else max(lg, 1)):
                        out = out - _lag(out, uid, tval, 1, tdelta)
                    nm = ("D." if lg == 1 else f"D{lg}.") + suffix
                else:  # S: seasonal difference
                    out = arr - _lag(arr, uid, tval, lg, tdelta)
                    nm = ("S." if lg == 1 else f"S{lg}.") + suffix
                new.append((nm, out))
        results = new
    return results


def _parse_term(tok: str, df: pd.DataFrame):
    """Split 'D.L.x' -> (prefix items, variable)."""
    if tok in df.columns:
        return [], tok
    parts = tok.split(".")
    if len(parts) == 1:
        raise KeyError(f"variable '{tok}' not found")
    var = parts[-1]
    if var not in df.columns:
        # allow variable names containing dots
        for j in range(1, len(parts)):
            cand = ".".join(parts[j:])
            if cand in df.columns:
                return parts[:j], cand
        raise KeyError(f"variable '{var}' not found (in '{tok}')")
    return parts[:-1], var


def _component(tok: str, df: pd.DataFrame, uid, tval, tdelta, forced_factor: bool, info: DesignInfo,
               allow_factor: bool):
    """Columns of one component: returns list of (name, array, is_factor_level_info)."""
    prefix, var = _parse_term(tok, df)
    kind = None          # 'factor' | 'cont' | None (undetermined)
    base = None
    ops = []
    for p in prefix:
        if p == "i":
            kind = "factor"
        elif _IB.match(p):
            kind, base = "factor", float(_IB.match(p).group(1))
        elif p == "c":
            kind = "cont"
        elif _TS.match(p) or _TSN.match(p):
            ops.append(p)
        else:
            raise ValueError(f"unknown prefix '{p}' in '{tok}'")
    if ops:
        info.has_ts = True
    if kind is None and forced_factor:
        kind = "factor"
    if kind == "factor":
        if not allow_factor:
            raise ValueError("factor variables not allowed with this estimator (fdgls)")
        info.has_factor = True
        col = df[var]
        if ops:
            raise ValueError("time-series operators on factor variables are not supported")
        lv = info.levels.get(var)
        if lv is None:
            lv = sorted(pd.unique(col.dropna()))
            if len(lv) > 200:
                raise ValueError(f"'{var}' has {len(lv)} levels; use c.{var} for a continuous variable")
            info.levels[var] = lv
        return "factor", var, col, lv, base
    # continuous (possibly with ts operators)
    vals = pd.to_numeric(df[var], errors="coerce").to_numpy(float)
    return "cont", var, _apply_ts(vals, ops, uid, tval, tdelta), None, None


def _factor_columns(var, col, levels, base, include_base: bool):
    cols = []
    lv = list(levels)
    if base is None:
        base_level = lv[0]
    else:
        match = [v for v in lv if float(v) == float(base)] if all(isinstance(v, (int, float, np.integer, np.floating)) for v in lv) else []
        if not match:
            raise ValueError(f"base level {base} not found in {var}")
        base_level = match[0]
    nan = col.isna().to_numpy()
    for v in lv:
        if (not include_base) and v == base_level:
            continue
        arr = (col.to_numpy() == v).astype(float)
        arr[nan] = np.nan
        cols.append((f"{_fmt_level(v)}.{var}", arr))
    return cols


def build_design(df: pd.DataFrame, tokens, uid, tval, tdelta, *, allow_factor=True, info: DesignInfo | None = None):
    """Expand a Stata-style variable list into a numeric DataFrame (columns in the order given)."""
    if isinstance(tokens, str):
        tokens = tokens.split()
    tokens = list(tokens)
    info = info or DesignInfo(tokens=tokens)
    uid = np.asarray(uid)
    tval = np.asarray(tval, float)
    out: dict[str, np.ndarray] = {}

    def add(name, arr):
        if name not in out:               # a repeated term is silently ignored, as in Stata
            out[name] = np.asarray(arr, float)

    for tok in tokens:
        if "#" in tok:
            full = "##" in tok
            parts = [p for p in re.split(r"#+", tok) if p]
            comps = [_component(p, df, uid, tval, tdelta, True, info, allow_factor) for p in parts]
            # expand every component
            lists, mains = [], []
            for comp in comps:
                if comp[0] == "factor":
                    _, var, col, lv, base = comp
                    lists.append(_factor_columns(var, col, lv, base, include_base=not full))
                    mains.append(_factor_columns(var, col, lv, base, include_base=False))
                else:
                    _, var, series, _, _ = comp
                    lists.append([("c." + sfx + var, arr) for sfx, arr in series])
                    mains.append([(sfx + var, arr) for sfx, arr in series])
            if full:                                    # a##b: main effects first
                for cols in mains:
                    for nm, arr in cols:
                        add(nm, arr)
            # interaction cells
            import itertools
            for combo in itertools.product(*lists):
                nm = "#".join(c[0] for c in combo)
                arr = np.ones(len(df))
                for c in combo:
                    arr = arr * c[1]
                add(nm, arr)
        else:
            comp = _component(tok, df, uid, tval, tdelta, False, info, allow_factor)
            if comp[0] == "factor":
                _, var, col, lv, base = comp
                for nm, arr in _factor_columns(var, col, lv, base, include_base=False):
                    add(nm, arr)
            else:
                _, var, series, _, _ = comp
                for sfx, arr in series:
                    add(sfx + var, arr)
    return pd.DataFrame(out, index=df.index), info
