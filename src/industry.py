"""Industry-month panel: labels (Greenwood-Shleifer-You style) and point-in-time features.

Every feature at month t uses data up to t only. Labels look 24 months ahead.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import data

warnings.filterwarnings("ignore", category=RuntimeWarning)

H = 24          # label horizon, months
CRASH = 0.40    # drawdown threshold


def price_index(ret: pd.DataFrame) -> pd.DataFrame:
    """Total-return index per industry; NaN before an industry's first return."""
    started = ret.notna().cumsum() > 0
    p = (1 + ret.fillna(0)).cumprod()
    # missing months inside a series stay missing (not silently treated as 0% returns)
    return p.where(started & ret.notna())


def forward_min_ratio(p: pd.DataFrame, h: int = H) -> pd.DataFrame:
    """min(P[t+1..t+h]) / P[t]; NaN where the full window is not yet observed."""
    fut = pd.concat([p.shift(-k) for k in range(1, h + 1)], keys=range(h)).groupby(level=1).min()
    fut = fut.reindex(p.index)
    complete = p.shift(-h).notna()
    return (fut / p).where(complete)


def forward_peak_drawdown(p: pd.DataFrame, h: int = H) -> pd.DataFrame:
    """Largest drawdown from any running peak (starting at P[t]) within t+1..t+h.
    Greenwood-Shleifer-You measure crashes this way; it is >= the drawdown from P[t]."""
    a = p.to_numpy()
    out = np.full(a.shape, np.nan)
    n = len(a)
    for i in range(n - h):
        win = a[i:i + h + 1]
        complete = ~np.isnan(win).any(axis=0)  # only windows with no missing months
        if not complete.any():
            continue
        peak = np.maximum.accumulate(win, axis=0)
        dd = 1 - win / peak
        out[i] = np.where(complete, np.max(dd[1:], axis=0), np.nan)
    out[np.isnan(a)] = np.nan
    out[n - h:] = np.nan
    return pd.DataFrame(out, index=p.index, columns=p.columns)


def build_panel() -> pd.DataFrame:
    ind = data.load_industries()
    ret, nfirms, size = ind["ret"], ind["nfirms"], ind["size"]
    mkt = data.load_market()["mkt"].reindex(ret.index)
    shl = data.load_shiller()
    rf = data.load_market()["rf"].reindex(ret.index)

    p = price_index(ret)
    pm = (1 + mkt).cumprod()
    lp, lpm = np.log(p), np.log(pm)

    def r(n):  # simple n-month return
        return p / p.shift(n) - 1

    mkt24 = pm / pm.shift(24) - 1
    feats = {
        "r24": r(24),
        "net24": r(24).sub(mkt24, axis=0),
        "r60": r(60),
        "r12": r(12),
        # acceleration: last 12m log return minus the prior 12m
        "accel": (lp - lp.shift(12)) - (lp.shift(12) - lp.shift(24)),
        "vol24": ret.rolling(24, min_periods=18).std() * np.sqrt(12),
        "dvol": ret.rolling(12, min_periods=10).std().pipe(lambda v: v - v.shift(12)) * np.sqrt(12),
        # issuance proxy: market-cap growth beyond what returns explain (new listings, share issues)
        "issue24": np.log((nfirms * size) / (nfirms * size).shift(24)) - (lp - lp.shift(24)),
        "dfirms24": np.log(nfirms / nfirms.shift(24)),
    }
    # book-to-market: KF annual value for year y is known at portfolio formation (end of June y)
    bm = data.load_bm()
    yr = pd.Series([t.year if t.month >= 7 else t.year - 1 for t in ret.index], index=ret.index)
    feats["log_bm"] = np.log(bm.reindex(yr.values).set_axis(ret.index)).reindex(columns=ret.columns)

    # market-state features, lagged one month for publication delay
    shl = shl.reindex(ret.index).ffill()  # Shiller file runs to 2026-12; ffill only covers gaps
    mstate = pd.DataFrame({
        "log_cape": np.log(shl["cape"]),
        "ecy": shl["ecy"],
        "term": shl["gs10"] / 100 - rf * 12,
        "mkt24": mkt24,
    }).shift(1)

    long = pd.concat({k: v.stack(future_stack=True) for k, v in feats.items()}, axis=1)
    long.index.names = ["date", "ind"]
    long = long.join(mstate, on="date")

    fmin = forward_min_ratio(p).stack(future_stack=True)
    long["fwd_min"] = fmin
    long["y"] = (long["fwd_min"] <= 1 - CRASH).astype(float).where(long["fwd_min"].notna())
    long["price"] = p.stack(future_stack=True)
    long["peak_dd"] = forward_peak_drawdown(p).stack(future_stack=True)
    long["y_peak"] = (long["peak_dd"] >= CRASH).astype(float).where(long["peak_dd"].notna())
    long["nfirms"] = nfirms.stack(future_stack=True)
    long = long.replace([np.inf, -np.inf], np.nan)
    return long.dropna(subset=["price"])


def runup_flags(panel: pd.DataFrame) -> pd.DataFrame:
    """Strict GSY run-up and the relaxed (net >= 50%) version used as the modelling sample."""
    strict = (panel["r24"] >= 1.0) & (panel["net24"] >= 1.0) & (panel["r60"] >= 0.5)
    relaxed = panel["net24"] >= 0.5
    return pd.DataFrame({"strict": strict, "relaxed": relaxed}, index=panel.index)


def episodes(flag: pd.Series, gap: int = 6) -> pd.Series:
    """Number consecutive run-up spells per industry (gaps up to `gap` months merge).
    Returns an episode id for flagged rows, NaN elsewhere."""
    f = flag[flag]
    df = f.reset_index()[["date", "ind"]]
    df["m"] = df["date"].map(lambda p: p.year * 12 + p.month)
    df = df.sort_values(["ind", "m"])
    new = (df.groupby("ind")["m"].diff().fillna(gap + 1) > gap)
    df["eid"] = new.cumsum()
    out = pd.Series(np.nan, index=flag.index)
    out.loc[pd.MultiIndex.from_frame(df[["date", "ind"]])] = df["eid"].values
    return out


FEATURES = ["r24", "net24", "r60", "accel", "vol24", "dvol", "issue24", "dfirms24", "log_bm",
            "log_cape", "ecy", "term", "mkt24"]
GROUPS = {
    "momentum/run-up": ["r24", "net24", "r60", "accel", "mkt24"],
    "volatility": ["vol24", "dvol"],
    "issuance": ["issue24", "dfirms24"],
    "valuation": ["log_bm"],
    "market state": ["log_cape", "ecy", "term"],
}
