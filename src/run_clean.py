"""Pre-registration v2: cleaned features + Froth-style model (see PREREGISTRATION_v2.md).

  python run_clean.py dev     # develop on test years 1955-2002, pick one variant
  python run_clean.py final   # score the pick once on 2003-2024 and apply the success rule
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
from sklearn.preprocessing import StandardScaler

import data
import evaluate as E
import industry as I

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "clean")
LOG = os.path.join(os.path.dirname(__file__), "..", "results", "improve", "try_log.csv")
os.makedirs(OUT, exist_ok=True)
PHASE = sys.argv[1] if len(sys.argv) > 1 else "dev"
DEV_END, FINAL_START, FINAL_END, GAP, MIN_FIRMS = 2002, 2003, 2024, 24, 10

# ------------------------------------------------------------------ cleaned features
panel = I.build_panel()
ind = data.load_industries()
ret, n, s = ind["ret"], ind["nfirms"], ind["size"]
mc = np.log(n * s)                                   # market cap at the START of month t
lr = np.log1p(ret)
resid = mc.shift(-1) - mc - lr                       # issuance during month t (known at end of t)
resid[resid.index.month == 6] = 0.0                  # change from end-June to July = annual reclassification
resid = resid.shift(1)                               # row t uses only months up to t-1 (conservative)
iss24c = resid.rolling(24, min_periods=18).sum()
share = np.log(n.div(n.sum(axis=1), axis=0))
dshare24 = share - share.shift(24)
p = I.price_index(ret)
newhigh = (p >= p.cummax()) & p.notna()
peaks24 = newhigh.astype(float).where(p.notna()).rolling(24, min_periods=18).sum()
st = lambda x: x.replace([np.inf, -np.inf], np.nan).stack(future_stack=True)
for name, v in {"iss24c": iss24c, "dshare24": dshare24, "peaks24": peaks24}.items():
    panel[name] = st(v).reindex(panel.index)
panel["relval"] = panel["log_bm"] - panel.groupby(level="date")["log_bm"].transform("mean")
panel["dd"] = 1 - panel["fwd_min"]
panel["t"] = E.month_num(panel.index.get_level_values("date"))
panel["year"] = panel.index.get_level_values("date").year

flags = I.runup_flags(panel)
big = panel["nfirms"] >= MIN_FIRMS
runup = flags["relaxed"] & big
panel["eid"] = I.episodes(runup, gap=6)
panel["is_runup"] = runup
ALLROWS = panel[big & panel["y"].notna()].sort_values("t").copy()      # Froth training universe
RUN = ALLROWS[ALLROWS["is_runup"]].copy()                              # scoring sample

CLEAN = ["r24", "accel", "vol24", "dvol", "iss24c", "dshare24", "relval", "peaks24"]
MINIMAL = ["r24", "vol24", "iss24c", "peaks24"]


class Prep:
    """Winsorize at training 1/99 percentiles, median-impute, standardize."""
    def fit(self, X):
        self.lo, self.hi = X.quantile(0.01), X.quantile(0.99)
        Xc = X.clip(self.lo, self.hi, axis=1)
        self.imp = SimpleImputer(strategy="median").fit(Xc)
        self.sc = StandardScaler().fit(self.imp.transform(Xc))
        return self

    def transform(self, X):
        return self.sc.transform(self.imp.transform(X.clip(self.lo, self.hi, axis=1)))


def year_weights(d):
    return 1.0 / d.groupby("year")["year"].transform("size").to_numpy()


def froth(cols, alpha):
    def fit_predict(train_all, train_run, test):
        pr = Prep().fit(train_all[cols])
        reg = Ridge(alpha=alpha).fit(pr.transform(train_all[cols]), train_all["dd"], sample_weight=year_weights(train_all))
        s_tr = reg.predict(pr.transform(train_run[cols])).reshape(-1, 1)
        mp = LogisticRegression(C=1e6).fit(s_tr, train_run["y"])
        return mp.predict_proba(reg.predict(pr.transform(test[cols])).reshape(-1, 1))[:, 1]
    return fit_predict


def clean_logit(cols):
    def fit_predict(train_all, train_run, test):
        tr = train_run[~train_run["dd"].between(0.35, 0.45)]
        w = 1.0 / tr.groupby("eid")["eid"].transform("size").to_numpy()
        pr = Prep().fit(tr[cols])
        m = LogisticRegression(C=0.1, max_iter=2000).fit(pr.transform(tr[cols]), tr["y"], sample_weight=w)
        return m.predict_proba(pr.transform(test[cols]))[:, 1]
    return fit_predict


def baseline(train_all, train_run, test):
    m = LogisticRegression(C=1e6).fit(train_run[["r24"]], train_run["y"])
    return m.predict_proba(test[["r24"]])[:, 1]


def climatology(train_all, train_run, test):
    return np.full(len(test), train_run["y"].mean())


VARIANTS = {
    "C1_froth_all_industries": froth(CLEAN, 10),
    "C2_clean_logit_runups": clean_logit(CLEAN),
    "C3_froth_minimal": froth(MINIMAL, 10),
    "C4_froth_alpha100": froth(CLEAN, 100),
}
BASE = {"baseline_r24": baseline, "climatology": climatology}


def run(models, start, end, score=RUN):
    out = pd.DataFrame(np.nan, index=score.index, columns=list(models))
    for y0 in range(start, end + 1):
        cut = y0 * 12 - GAP
        tr_all, tr_run = ALLROWS[ALLROWS["t"] <= cut], RUN[RUN["t"] <= cut]
        te = score["year"] == y0
        if te.sum() == 0 or tr_run["y"].sum() < 10:
            continue
        for k, f in models.items():
            out.loc[te, k] = f(tr_all, tr_run, score[te])
    return out


def wy(y, p, years):
    return E.within_group_auc(np.asarray(y), np.asarray(p), np.asarray(years))[0]


def log_try(name, phase, v):
    row = pd.DataFrame([{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": phase,
                         "variant": name, "within_year_auc": round(v, 4)}])
    row.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)


if PHASE == "dev":
    P = run({**BASE, **VARIANTS}, 1955, DEV_END)
    ok = P.notna().all(axis=1)
    y, yrs = RUN["y"][ok], RUN["year"][ok]
    res = {k: wy(y, P[k][ok], yrs) for k in P if k != "climatology"}
    for k, v in res.items():
        log_try(k, "dev_v2", v)
    tab = pd.Series(res, name="within_year_auc_1955_2002").to_frame()
    tab["minus_baseline"] = tab.iloc[:, 0] - res["baseline_r24"]
    tab.to_csv(os.path.join(OUT, "dev_results.csv"))
    best = max(res[k] for k in VARIANTS)
    pick = [k for k in VARIANTS if res[k] == best][0]
    json.dump({"picked": pick, "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "dev_rows": int(ok.sum()), "dev_pos": int(y.sum())}, open(os.path.join(OUT, "frozen_pick.json"), "w"), indent=2)
    P.to_csv(os.path.join(OUT, "dev_predictions.csv"))
    print(tab.round(4).to_string()); print("PICKED", pick)

elif PHASE == "final":
    if os.path.exists(os.path.join(OUT, "final_results.json")):
        sys.exit("final test already run once; refusing to run again")
    pick = json.load(open(os.path.join(OUT, "frozen_pick.json")))["picked"]
    models = {**BASE, pick: VARIANTS[pick]}
    dev = pd.read_csv(os.path.join(OUT, "dev_predictions.csv"), index_col=[0, 1])[list(models)]
    fin = run(models, FINAL_START, FINAL_END)
    full = fin.copy()
    m_dev = (RUN["year"] <= DEV_END).to_numpy()
    full.iloc[m_dev] = dev.to_numpy()[m_dev]
    yr = RUN["year"].to_numpy()
    out = {"picked": pick, "periods": {}}
    for name, (a, b) in {"1955-2002": (1955, DEV_END), "2003-2024": (FINAL_START, FINAL_END), "1955-2024": (1955, FINAL_END)}.items():
        sel = (yr >= a) & (yr <= b) & full.notna().all(axis=1).to_numpy()
        y = RUN["y"].to_numpy()[sel]
        out["periods"][name] = {"rows": int(sel.sum()), "pos": int(y.sum()),
                                **{k: {"within_year_auc": wy(y, full[k].to_numpy()[sel], yr[sel]),
                                       "brier_skill": E.brier_skill(y, full[k].to_numpy()[sel], full["climatology"].to_numpy()[sel])}
                                   for k in models if k != "climatology"}}
    sel = (yr >= 1955) & (yr <= FINAL_END) & full.notna().all(axis=1).to_numpy()
    y, yrs = RUN["y"].to_numpy()[sel], yr[sel]
    pb, pc = full["baseline_r24"].to_numpy()[sel], full[pick].to_numpy()[sel]
    uy = np.unique(yrs); idx = {u: np.flatnonzero(yrs == u) for u in uy}
    rng = np.random.default_rng(0); wins = []
    for _ in range(300):
        pk = rng.choice(uy, len(uy), replace=True)
        ii = np.concatenate([idx[u] for u in pk]); g = np.repeat(np.arange(len(pk)), [len(idx[u]) for u in pk])
        wins.append(E.within_group_auc(y[ii], pc[ii], g)[0] > E.within_group_auc(y[ii], pb[ii], g)[0])
    P_ = out["periods"]
    c1 = all(P_[q][pick]["within_year_auc"] - P_[q]["baseline_r24"]["within_year_auc"] >= 0.03 for q in ("1955-2002", "2003-2024"))
    c2 = float(np.mean(wins)) >= 0.80
    c3 = P_["1955-2024"][pick]["brier_skill"] >= P_["1955-2024"]["baseline_r24"]["brier_skill"]
    out["verdict"] = {"gain_both_periods_ge_0.03": c1, "share_resamples_better": float(np.mean(wins)),
                      "beats_in_80pct": c2, "brier_not_worse": c3, "BEATS_BASELINE": bool(c1 and c2 and c3)}
    log_try(pick, "final_v2", P_["2003-2024"][pick]["within_year_auc"])
    # secondary: Froth setting, all industries, 1955-2024 (C1 vs an r24 ranking)
    if pick.startswith("C1") or pick.startswith("C3") or pick.startswith("C4"):
        A = run({pick: VARIANTS[pick]}, 1955, FINAL_END, score=ALLROWS)
        ok = A[pick].notna().to_numpy()
        out["secondary_all_industries"] = {
            "rows": int(ok.sum()), "pos": int(ALLROWS["y"].to_numpy()[ok].sum()),
            pick: wy(ALLROWS["y"][ok], A[pick][ok], ALLROWS["year"][ok]),
            "r24_rank": wy(ALLROWS["y"][ok], ALLROWS["r24"].fillna(0)[ok], ALLROWS["year"][ok]),
            "vol24_rank": wy(ALLROWS["y"][ok], ALLROWS["vol24"].fillna(0)[ok], ALLROWS["year"][ok])}
    out["run_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    json.dump(out, open(os.path.join(OUT, "final_results.json"), "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
