"""Main analysis: which industry run-ups crash? (Replication, model comparison, eras, crash-start model, frozen tests.)

Primary ranking metric: within-year AUC (pooled AUC moves with refit-to-refit shifts in the
overall prediction level). Every within-period AUC is reported with its pair count and left
blank when it rests on fewer than 50 positive-negative comparisons.

Run:  python run_industry.py              (MIN_FIRMS=10, results/)
      MIN_FIRMS=0 python run_industry.py  (results/minfirms_0/)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import evaluate as E
import industry as I

MIN_FIRMS = int(os.environ.get("MIN_FIRMS", 10))
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "" if MIN_FIRMS == 10 else f"minfirms_{MIN_FIRMS}")
os.makedirs(OUT, exist_ok=True)
MIN_PAIRS = 50
pd.set_option("display.width", 240)


def ym(s):
    p = pd.Period(s, "M"); return p.year * 12 + p.month - 1


def save(df, name):
    df.to_csv(os.path.join(OUT, name)); return df


panel = I.build_panel()
flags = I.runup_flags(panel)
panel["t"] = E.month_num(panel.index.get_level_values("date"))
R = {"min_firms": MIN_FIRMS}

# ================================================================ 1. replication grid
rep = []
for mf in [0, 10, 20]:
    for gap in [6, 24]:
        fl = flags["strict"] & (panel["nfirms"] >= mf)
        first = panel.assign(eid=I.episodes(fl, gap=gap)).dropna(subset=["eid"]).groupby("eid").head(1)
        yr = first.index.get_level_values("date").year
        w = first[(yr >= 1928) & (yr <= 2012)]
        rep.append({"min_firms": mf, "merge_gap_months": gap, "episodes": len(w),
                    "crash_from_current": int(w["y"].sum()), "crash_from_peak": int(w["y_peak"].sum())})
save(pd.DataFrame(rep), "replication_grid.csv")
R["replication"] = [r for r in rep if r["min_firms"] == 10 and r["merge_gap_months"] == 24][0]

# ================================================================ 2. modelling sample
in_sample = flags["relaxed"] & (panel["nfirms"] >= MIN_FIRMS)
eid_all = I.episodes(in_sample, gap=6)
df = panel.assign(eid=eid_all)[in_sample].dropna(subset=["y"]).sort_values("t").copy()
F = I.FEATURES
F_NOMKT = [f for f in F if f not in I.GROUPS["market state"] + ["mkt24"]]
R["sample"] = {"rows": int(len(df)), "positive_rows": int(df["y"].sum()), "episodes": int(df["eid"].nunique()),
               "episodes_with_crash": int(df.groupby("eid")["y"].max().sum())}


class Climatology:
    """Predicts the training base rate: the honest real-time 'no skill' reference."""
    def fit(self, X, y): self.p = float(np.mean(y)); return self
    def predict_proba(self, X): return np.c_[np.full(len(X), 1 - self.p), np.full(len(X), self.p)]


models = {
    "climatology": lambda: Climatology(),
    "base_logit_r24": lambda: E.logit(["r24"]),
    "enet_all": lambda: E.enet(F),
    "enet_no_mkt": lambda: E.enet(F_NOMKT),
    "gbm_all": lambda: E.gbm(F),
    "gbm_no_mkt": lambda: E.gbm(F_NOMKT),
    # Platt recalibration on the most recent 10 years of each window (consistent early model, C=1)
    "base_logit_r24_platt": lambda: E.Calibrated(E.logit(["r24"])),
    "enet_all_platt": lambda: E.Calibrated(E.enet(F)),
    "gbm_all_platt": lambda: E.Calibrated(E.gbm(F)),
}
if os.environ.get("TUNE", "1") == "1":
    # nested time-series tuning: choose by log-loss on the last 10 years of each window
    models["enet_all_tuned"] = lambda: E.Tuned([lambda c=c: E.enet(F, C=c) for c in (0.01, 0.03, 0.1, 0.3)])
    models["gbm_all_tuned"] = lambda: E.Tuned([lambda d=d, n=n: E.gbm(F, max_depth=d, num_leaves=2 ** d, n_estimators=n)
                                               for d in (1, 2, 3) for n in (100, 300)])

# ================================================================ 3. expanding window (primary)
ew = pd.DataFrame({k: E.expanding_window(df, m, F, start_year=1955) for k, m in models.items()})
ok = ew.notna().all(axis=1)
ev, ewp = df[ok], ew[ok]
month = ev.index.get_level_values("date").astype(str)
year = ev.index.get_level_values("date").year

rows = {}
for k in ewp:
    if k == "climatology":
        continue
    m = E.metrics(ev["y"], ewp[k].to_numpy())
    m["auc_within_year"], m["pairs_within_year"] = E.within_auc_or_nan(ev["y"], ewp[k], year, MIN_PAIRS)
    m["auc_within_month"], m["pairs_within_month"] = E.within_auc_or_nan(ev["y"], ewp[k], month, MIN_PAIRS)
    m["brier_skill_vs_climatology"] = E.brier_skill(ev["y"], ewp[k], ewp["climatology"])
    m["mean_pred"] = float(ewp[k].mean())
    rows[k] = m
ew_tab = pd.DataFrame(rows).T
boot = E.cluster_bootstrap(ev["y"].to_numpy(), {k: ewp[k].to_numpy() for k in ewp if k != "climatology"},
                           ev["eid"].to_numpy(), baseline="base_logit_r24")
ew_tab = ew_tab.join(boot[["auc_lo90", "auc_hi90", "d_vs_base", "share_resamples_better"]])
# within-year AUC bootstrap over years (the primary metric), paired against the baseline
rng = np.random.default_rng(0)
yrs = np.unique(year)
yv = ev["y"].to_numpy()
idx_by_year = {y_: np.flatnonzero(year == y_) for y_ in yrs}
wy = {k: [] for k in rows}
for _ in range(200):
    pick = rng.choice(yrs, len(yrs), replace=True)
    ii = np.concatenate([idx_by_year[y_] for y_ in pick])
    grp = np.repeat(np.arange(len(pick)), [len(idx_by_year[y_]) for y_ in pick])
    for k in rows:
        wy[k].append(E.within_group_auc(yv[ii], ewp[k].to_numpy()[ii], grp)[0])
for k in rows:
    v = np.array(wy[k]); d = v - np.array(wy["base_logit_r24"])
    ew_tab.loc[k, "wy_auc_lo90"], ew_tab.loc[k, "wy_auc_hi90"] = np.nanpercentile(v, [5, 95])
    ew_tab.loc[k, "wy_share_resamples_better"] = np.nan if k == "base_logit_r24" else np.nanmean(d > 0)
cols_first = ["auc_within_year", "wy_auc_lo90", "wy_auc_hi90", "wy_share_resamples_better", "pairs_within_year",
              "auc", "auc_within_month", "pairs_within_month", "brier", "brier_skill_vs_climatology", "mean_pred"]
ew_tab = save(ew_tab[cols_first + [c for c in ew_tab.columns if c not in cols_first]], "industry_expanding_window.csv")
R["expanding_window"] = {"test_rows": int(len(ev)), "test_pos": int(ev["y"].sum()),
                         "test_episodes": int(ev["eid"].nunique()), "test_years": int(len(yrs))}

# per-era with pair counts
eras = {"1955-79": (1955, 1979), "1980-95": (1980, 1995), "1996-2002": (1996, 2002), "2003-24": (2003, 2024),
        "all except 1996-2002": None}
era_rows = []
for name, rng_ in eras.items():
    sel = ~((year >= 1996) & (year <= 2002)) if rng_ is None else (year >= rng_[0]) & (year <= rng_[1])
    for k in [m for m in ["base_logit_r24", "enet_all", "enet_no_mkt", "gbm_all", "gbm_no_mkt", "enet_all_tuned",
                          "gbm_all_tuned"] if m in ewp]:
        m = E.metrics(ev["y"][sel], ewp[k][sel].to_numpy())
        wyv, wyn = E.within_auc_or_nan(ev["y"][sel], ewp[k][sel], year[sel], MIN_PAIRS)
        wmv, wmn = E.within_auc_or_nan(ev["y"][sel], ewp[k][sel], month[sel], MIN_PAIRS)
        era_rows.append({"era": name, "model": k, "rows": m["n"], "pos": m["pos"], "auc_pooled": m.get("auc"),
                         "auc_within_year": wyv, "pairs_within_year": wyn,
                         "auc_within_month": wmv, "pairs_within_month": wmn})
era_tab = save(pd.DataFrame(era_rows), "industry_by_era.csv")
for k in ["base_logit_r24", "enet_all", "gbm_all", "enet_all_platt"]:
    save(E.reliability(ev["y"], ewp[k]), f"reliability_{k}.csv")

# ================================================================ 4. leave-one-wave-out (sensitivity: trains on later waves)
waves = {
    "1929-32": (ym("1927-01"), ym("1932-06")), "1937": (ym("1935-01"), ym("1938-03")),
    "1973-74": (ym("1971-01"), ym("1974-12")), "1987": (ym("1985-06"), ym("1987-12")),
    "2000-02": (ym("1998-01"), ym("2002-09")), "2008-09": (ym("2006-06"), ym("2009-03")),
    "2022": (ym("2020-06"), ym("2022-10")),
}
lowo_models = ["base_logit_r24", "enet_all", "enet_no_mkt", "gbm_all"]
lowo = pd.DataFrame({k: E.leave_one_wave_out(df, models[k], F, waves) for k in lowo_models})
pw = []
for name, (a, b) in waves.items():
    sel = (df["t"] >= a) & (df["t"] <= b)
    row = {"wave": name, "rows": int(sel.sum()), "pos": int(df["y"][sel].sum())}
    for k in lowo_models:
        row[k] = E.metrics(df["y"][sel], lowo[k][sel].to_numpy()).get("auc", np.nan)
    pw.append(row)
pw = pd.DataFrame(pw).set_index("wave")
pw.loc["mean of waves with crashes"] = pw[pw["pos"] > 0][lowo_models].mean()
save(pw, "industry_lowo_per_wave.csv")

# ================================================================ 5. episode-level model (one row per run-up)
ep = df.groupby("eid").head(1).copy()
ep_models = {k: models[k] for k in ["climatology", "base_logit_r24", "enet_all", "enet_no_mkt"]}
ep_models["gbm_all"] = lambda: E.gbm(F, min_child_samples=15)
ep_pred = pd.DataFrame({k: E.expanding_window(ep, m, F, start_year=1955, min_pos=10) for k, m in ep_models.items()})
okp = ep_pred.notna().all(axis=1)
ep_tab = {}
for k in ep_pred:
    if k == "climatology":
        continue
    m = E.metrics(ep["y"][okp], ep_pred[k][okp].to_numpy())
    m["brier_skill_vs_climatology"] = E.brier_skill(ep["y"][okp], ep_pred[k][okp], ep_pred["climatology"][okp])
    ep_tab[k] = m
ep_tab = pd.DataFrame(ep_tab).T
ep_year = ep.index.get_level_values("date").year[okp.to_numpy()]
ep_boot = E.cluster_bootstrap(ep["y"][okp].to_numpy(),
                              {k: ep_pred[k][okp].to_numpy() for k in ep_pred if k != "climatology"},
                              (ep_year // 3).astype(str), baseline="base_logit_r24")
ep_tab = save(ep_tab.join(ep_boot[["auc_lo90", "auc_hi90", "d_vs_base", "share_resamples_better"]]),
              "industry_episode_level.csv")
R["episode_level_note"] = (f"{int(ep['y'].sum())} of {int(df.groupby('eid')['y'].max().sum())} crashing episodes "
                           "crash within 24 months of the run-up's first month")

# ================================================================ 6. discrete-time hazard model
# Episodes come from the in-sample flags (not the labelled rows), so recent run-ups are kept.
# An industry is at risk in one episode at a time: a new run-up that starts while an earlier
# episode's 36-month window is still open is not added again (no duplicated industry-months).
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
assert not haz.index.duplicated().any()
lagged = panel[F].groupby(level="ind").shift(1)   # features known at the start of the month
haz = haz.join(lagged).join(panel[["t"]]).sort_values("t")
HF = F + ["months_since_start"]
haz_models = {
    "climatology": lambda: Climatology(),
    "hazard_time_only": lambda: E.logit(["months_since_start"]),
    # benchmarks that only detect a drawdown already under way
    "hazard_momentum_benchmark": lambda: E.logit(["months_since_start", "accel", "r24"]),
    "hazard_drawdown_MECHANICAL": lambda: E.logit(["months_since_start", "dd_from_peak_prev"]),
    "hazard_enet_all": lambda: E.enet(HF),
    "hazard_gbm_all": lambda: E.gbm(HF, min_child_samples=30),
}
hz = pd.DataFrame({k: E.expanding_window(haz, m, HF + ["dd_from_peak_prev"], start_year=1955, gap=1, min_pos=10)
                   for k, m in haz_models.items()})
okh = hz.notna().all(axis=1)
hmonth = haz.index.get_level_values("date").astype(str)[okh.to_numpy()]
hz_tab = {}
for k in hz:
    if k == "climatology":
        continue
    m = E.metrics(haz["y"][okh], hz[k][okh].to_numpy())
    m["auc_within_month"], m["pairs_within_month"] = E.within_auc_or_nan(haz["y"][okh], hz[k][okh], hmonth, MIN_PAIRS)
    m["brier_skill_vs_climatology"] = E.brier_skill(haz["y"][okh], hz[k][okh], hz["climatology"][okh])
    hz_tab[k] = m
hz_tab = pd.DataFrame(hz_tab).T
hz_tab["auc_gain_vs_momentum_benchmark"] = hz_tab["auc"] - hz_tab.loc["hazard_momentum_benchmark", "auc"]
hz_tab = save(hz_tab, "industry_hazard.csv")
R["hazard"] = {"rows": int(len(haz)), "events": int(haz["y"].sum()),
               "episodes": int((haz["start"] + haz.index.get_level_values("ind")).nunique()),
               "test_events": int(haz["y"][okh].sum()),
               "test_event_months": int(haz[okh & (haz["y"] == 1)].index.get_level_values("date").nunique())}

# ================================================================ 7. frozen-model tests
# Tech list fixed in advance as the five Ken French industries most exposed to the 1990s internet
# boom; documented here and in the write-up. Each model's alarm threshold is set so that it alarms
# in the same share of training months (the training crash rate), making hit counts comparable.
TECH = ["Chips", "Softw", "Hardw", "Telcm", "BusSv"]
FROZEN_MODELS = ["base_logit_r24", "enet_all", "enet_no_mkt", "gbm_all"]


def frozen_test(train_end, start, end, name, split_tech):
    tr = df[df["t"] <= ym(train_end)]
    dates = panel.index.get_level_values("date")
    sel = (dates >= pd.Period(start, "M")) & (dates <= pd.Period(end, "M")) & in_sample.to_numpy()
    sc = panel[sel].copy()
    sc["eid"] = eid_all.reindex(sc.index)
    sc["tech"] = sc.index.get_level_values("ind").isin(TECH)
    alarm_rate = tr["y"].mean()
    thr = {}
    for k in FROZEN_MODELS:
        m = models[k]().fit(tr[F], tr["y"])
        thr[k] = float(np.quantile(m.predict_proba(tr[F])[:, 1], 1 - alarm_rate))
        sc[k] = m.predict_proba(sc[F])[:, 1]
    lab = sc.dropna(subset=["y"])
    groups = [("tech", lab[lab["tech"]]), ("non-tech (placebo)", lab[~lab["tech"]])] if split_tech else [("all", lab)]
    out = []
    for gname, g in groups:
        for k in FROZEN_MODELS:
            m = E.metrics(g["y"], g[k].to_numpy())
            wm, wn = E.within_auc_or_nan(g["y"], g[k], g.index.get_level_values("date").astype(str), MIN_PAIRS)
            ep_rows = []
            for _, x in g.groupby("eid"):
                al = x[k] >= thr[k]
                crashed = x["y"].max() == 1
                hit = crashed and bool((al & (x["t"] <= x.loc[x["y"] == 1, "t"].max())).any())
                ep_rows.append((crashed, hit, (not crashed) and bool(al.any())))
            e = np.array(ep_rows, dtype=bool).reshape(-1, 3)
            out.append({"test": name, "group": gname, "model": k, "rows": m["n"], "pos": m["pos"],
                        "auc": m.get("auc"), "auc_within_month": wm, "pairs_within_month": wn,
                        "episodes": len(e), "crashed_episodes": int(e[:, 0].sum()),
                        "hits": int(e[:, 1].sum()), "false_alarms": int(e[:, 2].sum()),
                        "alarm_share_of_rows": float((g[k] >= thr[k]).mean()),
                        "threshold": round(thr[k], 3), "train_alarm_rate": round(alarm_rate, 3)})
    sc.reset_index().to_csv(os.path.join(OUT, f"frozen_{name}_scores.csv"), index=False)
    return out


frozen = save(pd.DataFrame(frozen_test("1992-12", "1995-01", "2002-12", "dotcom", True)
                           + frozen_test("1968-12", "1971-01", "1975-12", "analog_1973", False)),
              "industry_frozen_tests.csv")

# ================================================================ 8. explanation: grouped TreeSHAP (|sum| per group)
full = E.gbm(F).fit(df[F], df["y"])
shap = pd.DataFrame(full.model.booster_.predict(df[F], pred_contrib=True)[:, :-1], columns=F, index=df.index)
grp = pd.DataFrame({g: shap[c].sum(axis=1).abs() for g, c in I.GROUPS.items()})
imp = pd.DataFrame({"mean_abs_shap": shap.abs().mean()}).sort_values("mean_abs_shap", ascending=False)
imp["enet_coef_std"] = pd.Series(E.enet(F).fit(df[F], df["y"]).model[-1].coef_[0], index=F)
save(imp, "industry_feature_importance.csv")
R["grouped_shap_mean_abs_of_group_sum"] = grp.mean().sort_values(ascending=False).round(4).to_dict()

# ================================================================ 9. latest month: rank in-domain industries
# Reported as percentiles of each model's scores on historical run-up months, not as
# probabilities (the models are not calibrated).
latest = panel.index.get_level_values("date").max()
now = panel.xs(latest, level="date").copy()
now["in_model_domain"] = in_sample.xs(latest, level="date")
for k in ["base_logit_r24", "enet_all", "gbm_all"]:
    m = models[k]().fit(df[F], df["y"])
    hist = m.predict_proba(df[F])[:, 1]
    now[k + "_pctile"] = [np.mean(hist <= v) * 100 for v in m.predict_proba(now[F])[:, 1]]
    now.loc[~now["in_model_domain"], k + "_pctile"] = np.nan
cols = ["r24", "net24", "nfirms", "in_model_domain", "base_logit_r24_pctile", "enet_all_pctile", "gbm_all_pctile"]
save(now.loc[TECH, cols].round(1), f"ai_industries_{latest}.csv")
save(now[now["in_model_domain"]][cols].round(1), f"all_in_domain_industries_{latest}.csv")
R["latest_month"] = str(latest)

json.dump(R, open(os.path.join(OUT, "industry_report.json"), "w"), indent=2, default=float)
print(json.dumps(R, indent=2, default=float))
print("\nEXPANDING WINDOW\n", ew_tab[["auc_within_year", "wy_auc_lo90", "wy_auc_hi90", "wy_share_resamples_better",
                                      "pairs_within_year", "auc", "auc_within_month", "pairs_within_month",
                                      "brier_skill_vs_climatology", "mean_pred"]].astype(float).round(3).to_string())
print("\nBY ERA\n", era_tab.round(3).to_string())
print("\nLOWO PER WAVE (sensitivity)\n", pw.round(3).to_string())
print("\nEPISODE LEVEL\n", ep_tab.astype(float).round(3).to_string())
print("\nHAZARD\n", hz_tab.astype(float).round(3).to_string())
print("\nFROZEN TESTS\n", frozen.round(3).to_string())
print("\nIMPORTANCE\n", imp.round(4).to_string())
print("\nLATEST\n", pd.read_csv(os.path.join(OUT, f"ai_industries_{latest}.csv")).to_string())
print(pd.read_csv(os.path.join(OUT, f"all_in_domain_industries_{latest}.csv")).to_string())
