"""Pre-registered attempt to beat the baseline (see PREREGISTRATION.md).

  python run_improve.py dev     # develop on test years 1955-2002, pick one variant per candidate
  python run_improve.py final   # score the frozen picks on 2003-2024 once, apply the success rule
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluate as E
import industry as I

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "improve")
os.makedirs(OUT, exist_ok=True)
PHASE = sys.argv[1] if len(sys.argv) > 1 else "dev"
DEV_END, FINAL_START, FINAL_END = 2002, 2003, 2024
MIN_FIRMS = 10

# ------------------------------------------------------------------ data
panel = I.build_panel()
flags = I.runup_flags(panel)
panel["t"] = E.month_num(panel.index.get_level_values("date"))
# relval: log B/M minus the cross-industry average that month (all industries, known at t)
panel["relval"] = panel["log_bm"] - panel.groupby(level="date")["log_bm"].transform("mean")
panel["dd"] = 1 - panel["fwd_min"]                      # continuous target: later max drawdown
panel["r24_x_relval"] = panel["r24"] * panel["relval"]
in_sample = flags["relaxed"] & (panel["nfirms"] >= MIN_FIRMS)
df = panel.assign(eid=I.episodes(in_sample, gap=6))[in_sample].dropna(subset=["y"]).sort_values("t").copy()
ALL = ["r24", "log_bm", "issue24", "relval", "r24_x_relval", "dd"]


# ------------------------------------------------------------------ models
class RidgeDD:
    """Ridge on the later drawdown; a training-set logit maps the score to a crash probability."""
    def __init__(self, cols, alpha):
        self.cols, self.alpha = cols, alpha

    def fit(self, X, y):
        self.reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=self.alpha))
        self.reg.fit(X[self.cols], X["dd"])
        s = self.reg.predict(X[self.cols]).reshape(-1, 1)
        self.map = LogisticRegression(C=1e6).fit(s, y)
        return self

    def predict_proba(self, X):
        return self.map.predict_proba(self.reg.predict(X[self.cols]).reshape(-1, 1))


class ClippedLogit:
    """Logit on r24 + relval with relval clipped at its training 1st/99th percentiles."""
    def fit(self, X, y):
        self.lo, self.hi = np.nanpercentile(X["relval"], [1, 99])
        self.m = E.logit(["r24", "relval"]).fit(self._x(X), y); return self
    def _x(self, X):
        X = X.copy(); X["relval"] = X["relval"].clip(self.lo, self.hi); return X
    def predict_proba(self, X): return self.m.predict_proba(self._x(X))


class Climatology:
    def fit(self, X, y): self.p = float(np.mean(y)); return self
    def predict_proba(self, X): return np.c_[np.full(len(X), 1 - self.p), np.full(len(X), self.p)]


A_FEATS = ["r24", "log_bm", "issue24", "relval"]
VARIANTS = {
    **{f"A{i+1}_ridge_alpha{a:g}": (lambda a=a: RidgeDD(A_FEATS, a)) for i, a in enumerate([0.1, 1, 10, 100, 1000])},
    "B1_r24_relval": lambda: E.logit(["r24", "relval"]),
    "B2_r24_relval_interaction": lambda: E.logit(["r24", "relval", "r24_x_relval"]),
    "B3_r24_relval_clipped": lambda: ClippedLogit(),
}
BASE = {"baseline_r24": lambda: E.logit(["r24"]), "climatology": lambda: Climatology()}


def run(models, start, end):
    return pd.DataFrame({k: E.expanding_window(df, m, ALL, start_year=start, end_year=end) for k, m in models.items()})


def wy_auc(y, p, years):
    return E.within_group_auc(y, p, years)[0]


def log_try(name, phase, wy):
    path = os.path.join(OUT, "try_log.csv")
    row = pd.DataFrame([{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": phase,
                         "variant": name, "within_year_auc": round(wy, 4)}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


year_of = df.index.get_level_values("date").year

if PHASE == "dev":
    P = run({**BASE, **VARIANTS}, 1955, DEV_END)
    ok = P.notna().all(axis=1)
    y, yrs = df["y"][ok], year_of[ok.to_numpy()]
    res = {k: wy_auc(y, P[k][ok], yrs) for k in P if k != "climatology"}
    for k, v in res.items():
        log_try(k, "dev", v)
    tab = pd.Series(res, name="within_year_auc_1955_2002").to_frame()
    tab["minus_baseline"] = tab.iloc[:, 0] - res["baseline_r24"]
    tab.to_csv(os.path.join(OUT, "dev_results.csv"))
    pick = {}
    for c in ("A", "B"):
        cand = {k: v for k, v in res.items() if k.startswith(c)}
        best = max(cand.values())
        pick[c] = [k for k in VARIANTS if k in cand and cand[k] == best][0]  # ties -> lower index
    json.dump({"picked": pick, "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "dev_rows": int(ok.sum()), "dev_pos": int(y.sum())}, open(os.path.join(OUT, "frozen_picks.json"), "w"), indent=2)
    P.to_csv(os.path.join(OUT, "dev_predictions.csv"))
    print(tab.round(4).to_string()); print("PICKED", pick)

elif PHASE == "final":
    if os.path.exists(os.path.join(OUT, "final_results.json")):
        sys.exit("final test already run once; refusing to run again")
    pick = json.load(open(os.path.join(OUT, "frozen_picks.json")))["picked"]
    models = {**BASE, **{pick[c]: VARIANTS[pick[c]] for c in ("A", "B")}}
    dev = pd.read_csv(os.path.join(OUT, "dev_predictions.csv"), index_col=[0, 1])
    fin = run(models, FINAL_START, FINAL_END)
    devp = dev[list(models)]
    devp.index = fin.index  # same row order (df), dev rows only filled for 1955-2002
    full = devp.where(devp.notna(), fin)
    rng = np.random.default_rng(0)
    out = {"picked": pick, "periods": {}}
    for name, (a, b) in {"1955-2002": (1955, DEV_END), "2003-2024": (FINAL_START, FINAL_END), "1955-2024": (1955, FINAL_END)}.items():
        sel = (year_of >= a) & (year_of <= b) & full.notna().all(axis=1).to_numpy()
        y, yrs = df["y"][sel], year_of[sel]
        out["periods"][name] = {"rows": int(sel.sum()), "pos": int(y.sum()),
                                **{k: {"within_year_auc": wy_auc(y, full[k][sel], yrs),
                                       "brier_skill": E.brier_skill(y, full[k][sel], full["climatology"][sel])}
                                   for k in models if k != "climatology"}}
    # year bootstrap over 1955-2024
    sel = (year_of >= 1955) & (year_of <= FINAL_END) & full.notna().all(axis=1).to_numpy()
    y, yrs = df["y"][sel].to_numpy(), year_of[sel]
    uy = np.unique(yrs); idx = {u: np.flatnonzero(yrs == u) for u in uy}
    wins = {pick[c]: [] for c in ("A", "B")}
    for _ in range(300):
        pk = rng.choice(uy, len(uy), replace=True)
        ii = np.concatenate([idx[u] for u in pk]); g = np.repeat(np.arange(len(pk)), [len(idx[u]) for u in pk])
        base = E.within_group_auc(y[ii], full["baseline_r24"].to_numpy()[sel][ii], g)[0]
        for k in wins:
            wins[k].append(E.within_group_auc(y[ii], full[k].to_numpy()[sel][ii], g)[0] > base)
    verdict = {}
    for k in wins:
        p = out["periods"]
        c1 = all(p[per][k]["within_year_auc"] - p[per]["baseline_r24"]["within_year_auc"] >= 0.03
                 for per in ("1955-2002", "2003-2024"))
        c2 = float(np.mean(wins[k])) >= 0.80
        c3 = p["1955-2024"][k]["brier_skill"] >= p["1955-2024"]["baseline_r24"]["brier_skill"]
        verdict[k] = {"gain_both_periods_ge_0.03": c1, "share_resamples_better": float(np.mean(wins[k])),
                      "beats_in_80pct": c2, "brier_not_worse": c3, "BEATS_BASELINE": bool(c1 and c2 and c3)}
        log_try(k, "final", p["2003-2024"][k]["within_year_auc"])
    out["verdict"] = verdict
    out["run_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    json.dump(out, open(os.path.join(OUT, "final_results.json"), "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
