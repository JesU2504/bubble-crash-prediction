"""Investing-rule and early-warning backtests (rules fixed in STRATEGY_RULES.md before any run).

  python run_strategy.py     # ~1 min; writes results/strategy/
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import data
import evaluate as E
import industry as I

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "strategy")
os.makedirs(OUT, exist_ok=True)
MIN_FIRMS, START, END = 10, "1956-01", "2024-12"
P_RISK, P_HAZ = 0.30, 0.03

panel = I.build_panel()
flags = I.runup_flags(panel)
panel["t"] = E.month_num(panel.index.get_level_values("date"))
F = I.FEATURES
in_sample = flags["relaxed"] & (panel["nfirms"] >= MIN_FIRMS)
eid_all = I.episodes(in_sample, gap=6)
run_all = panel.assign(eid=eid_all)[in_sample].sort_values("t").copy()      # every run-up month
lab = run_all.dropna(subset=["y"])                                         # labelled ones (training)


# ------------------------------------------------------------------ real-time crash scores, every run-up month
def realtime(make_model, feats, rows, train, start=1955, gap=24):
    out = pd.Series(np.nan, index=rows.index)
    yrs = rows["t"].to_numpy() // 12
    for y0 in range(start, int(yrs.max()) + 1):
        tr = train[train["t"] <= y0 * 12 - gap]
        te = yrs == y0
        if te.sum() == 0 or tr["y"].sum() < 10:
            continue
        m = make_model().fit(tr[feats + ["t"]], tr["y"])
        out[te] = m.predict_proba(rows.loc[te, feats + ["t"]])[:, 1]
    return out


risk = pd.DataFrame({
    "base": realtime(lambda: E.logit(["r24"]), F, run_all, lab),
    "enet": realtime(lambda: E.enet(F), F, run_all, lab),
})

# ------------------------------------------------------------------ crash-start (hazard) scores, as in run_industry.py
prices = panel["price"].unstack("ind")
starts = panel.assign(eid=eid_all).dropna(subset=["eid"]).groupby("eid").head(1)
haz_rows, busy_until = [], {}
for (d0, ind) in starts.sort_index(level="date").index:
    if ind in busy_until and d0 <= busy_until[ind]:
        continue
    s = prices[ind].loc[d0:].iloc[:37]
    dd = 1 - s / s.cummax()
    last = d0
    for k, (d, v) in enumerate(dd.items()):
        if k == 0:
            continue
        if np.isnan(v):
            break
        haz_rows.append({"date": d, "ind": ind, "start": str(d0), "months_since_start": k,
                         "dd_from_peak_prev": float(dd.iloc[k - 1]), "y": int(v >= I.CRASH)})
        last = d
        if v >= I.CRASH:
            break
    busy_until[ind] = last
haz = pd.DataFrame(haz_rows).set_index(["date", "ind"])
haz = haz.join(panel[F].groupby(level="ind").shift(1)).join(panel[["t"]]).sort_values("t")
HF = F + ["months_since_start"]
hz = pd.DataFrame({
    "gbm": E.expanding_window(haz, lambda: E.gbm(HF, min_child_samples=30), HF + ["dd_from_peak_prev"], start_year=1955, gap=1, min_pos=10),
    "momentum": E.expanding_window(haz, lambda: E.logit(["months_since_start", "accel", "r24"]), HF + ["dd_from_peak_prev"], start_year=1955, gap=1, min_pos=10),
})

# ------------------------------------------------------------------ holdings masks, aligned to the month the return is earned
ind = data.load_industries()
ret = ind["ret"]
elig = (ind["nfirms"] >= MIN_FIRMS) & ret.notna()
rf = data.load_market()["rf"].reindex(ret.index)


def to_wide(s):
    return s.unstack("ind").reindex(index=ret.index, columns=ret.columns)


runup_flag = to_wide(in_sample.astype(float)).fillna(0).astype(bool)
drop = {
    "S0_hold_all": pd.DataFrame(False, index=ret.index, columns=ret.columns),
    # decided at the end of month t, applied in month t+1
    "S1_avoid_all_runups": runup_flag.shift(1, fill_value=False),
    "S2_baseline_risk": to_wide(risk["base"] >= P_RISK).fillna(False).astype(bool).shift(1, fill_value=False),
    "S3_enet_risk": to_wide(risk["enet"] >= P_RISK).fillna(False).astype(bool).shift(1, fill_value=False),
    # hazard scores already use only data before the month they apply to
    "S4_early_warning_gbm": to_wide(hz["gbm"] >= P_HAZ).fillna(False).astype(bool),
    "S5_early_warning_momentum": to_wide(hz["momentum"] >= P_HAZ).fillna(False).astype(bool),
}
win = (ret.index >= pd.Period(START, "M")) & (ret.index <= pd.Period(END, "M"))

port, dropped_share = {}, {}
for k, d in drop.items():
    hold = elig & ~d
    w = hold.div(hold.sum(axis=1), axis=0)
    port[k] = (w * ret.fillna(0)).sum(axis=1)[win]
    dropped_share[k] = ((elig & d).sum(axis=1) / elig.sum(axis=1))[win]
port = pd.DataFrame(port)
rfw = rf[win]


def stats(r, rfr):
    ex = r - rfr
    cum = (1 + r).cumprod()
    return {"annual_return": (1 + r).prod() ** (12 / len(r)) - 1, "volatility": r.std() * np.sqrt(12),
            "sharpe": ex.mean() / ex.std() * np.sqrt(12), "max_drawdown": float((1 - cum / cum.cummax()).max()),
            "worst_12m": float(((1 + r).rolling(12).apply(np.prod, raw=True) - 1).min())}


periods = {"1956-2024": ("1956-01", "2024-12"), "1956-2002": ("1956-01", "2002-12"), "2003-2024": ("2003-01", "2024-12")}
rows = []
for pname, (a, b) in periods.items():
    m = (port.index >= pd.Period(a, "M")) & (port.index <= pd.Period(b, "M"))
    for k in port:
        rows.append({"period": pname, "portfolio": k, **stats(port[k][m], rfw[m]),
                     "avg_share_dropped": float(dropped_share[k][m].mean())})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "strategy_performance.csv"), index=False)

# year bootstrap: share of resamples where a rule's annual return beats S0
yrs = port.index.year
rng = np.random.default_rng(0)
uy = np.unique(yrs)
boot = {}
for k in port:
    if k == "S0_hold_all":
        continue
    diff = (port[k] - port["S0_hold_all"]).groupby(yrs).sum()
    boot[k] = float(np.mean([diff.loc[rng.choice(uy, len(uy))].mean() > 0 for _ in range(1000)]))

# crashed run-ups: was each rule out of the industry before the 40% fall was complete?
crash_ep = haz[haz["y"] == 1].reset_index()[["date", "ind", "start"]]
crash_ep = crash_ep[(crash_ep["date"] >= pd.Period(START, "M")) & (crash_ep["date"] <= pd.Period(END, "M"))]
caught = []
for _, r in crash_ep.iterrows():
    row = {"industry": r["ind"], "runup_start": r["start"], "crash_month": str(r["date"])}
    s0 = pd.Period(r["start"], "M")
    for k, d in drop.items():
        if k == "S0_hold_all":
            continue
        span = d.loc[s0:r["date"], r["ind"]]
        row[k] = bool(span.loc[r["date"]]) if r["date"] in span.index else False   # out during the crash month
        row[k + "_months_out_before"] = int(span.iloc[:-1].sum())
    caught.append(row)
caught = pd.DataFrame(caught)
caught.to_csv(os.path.join(OUT, "crash_episodes_caught.csv"), index=False)

useful = {}
for k in port:
    if k == "S0_hold_all":
        continue
    t = tab.set_index(["period", "portfolio"])
    useful[k] = all(t.loc[(p, k), "sharpe"] > t.loc[(p, "S0_hold_all"), "sharpe"] and
                    t.loc[(p, k), "max_drawdown"] < t.loc[(p, "S0_hold_all"), "max_drawdown"]
                    for p in ("1956-2002", "2003-2024"))
summary = {"share_resamples_beating_hold_all": boot,
           "crash_episodes": int(len(caught)),
           "out_during_crash_month": {k: int(caught[k].sum()) for k in drop if k != "S0_hold_all"},
           "useful_by_preset_rule": useful}
json.dump(summary, open(os.path.join(OUT, "strategy_summary.json"), "w"), indent=2)
pd.set_option("display.width", 200)
print(tab.round(3).to_string(index=False))
print(json.dumps(summary, indent=2))

# ------------------------------------------------------------------ added after the first run (descriptive, not in the rules):
# how did the dropped industry-months do relative to the hold-everything portfolio in the same month?
avoid = []
for k, d in drop.items():
    if k == "S0_hold_all":
        continue
    dm = (elig & d)[win]
    rel = ret[win].sub(port["S0_hold_all"], axis=0)[dm].stack().dropna()
    avoid.append({"portfolio": k, "industry_months_dropped": int(dm.values.sum()),
                  "avg_monthly_return_vs_portfolio": float(rel.mean()),
                  "share_months_below_portfolio": float((rel < 0).mean())})
avoid = pd.DataFrame(avoid)
avoid.to_csv(os.path.join(OUT, "dropped_months_relative_return.csv"), index=False)
print(avoid.round(4).to_string(index=False))
