"""Country-panel check: does the BIS credit-to-GDP gap warn of systemic banking crises?

Crisis start years come from Laeven and Valencia (2026), Table A1.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import data
import evaluate as E

OUT = os.path.join(os.path.dirname(__file__), "..", "results")

# Laeven-Valencia (2026) Table A1, parsed from the IMF WP 2026/094 PDF into a CSV.
# Borderline episodes are left out of the main label (INCLUDE_BORDERLINE switches them on).
INCLUDE_BORDERLINE = False
_lv = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "laeven_valencia_2026_tableA1.csv"))
if not INCLUDE_BORDERLINE:
    _lv = _lv[~_lv["borderline"]]
_raw = pd.read_csv(os.path.join(data.RAW, "WS_CREDIT_GAP_csv_flat.csv"),
                   usecols=["BORROWERS_CTY:Borrowers' country"]).iloc[:, 0].unique()
_alias = {"Czechia": "Czech Republic"}
CRISES = {}
for item in _raw:
    iso, name = item.split(": ", 1)
    if iso == "XM":
        continue
    CRISES[iso] = sorted(_lv.loc[_lv["country"] == _alias.get(name, name), "start"].tolist())
H = 12       # quarters ahead
ONGOING = 8  # quarters dropped after each crisis start

gap = data.load_credit_gap()
gap = gap[[c for c in CRISES if c in gap.columns]]
rows = []
for c in gap.columns:
    s = gap[c].dropna()
    starts = [pd.Period(f"{y}Q1", "Q") for y in CRISES[c]]  # rule: start year -> Q1
    for q, v in s.items():
        ahead = [st for st in starts if 0 < (st - q).n <= H]
        during = [st for st in starts if 0 <= (q - st).n < ONGOING]
        rows.append({"cty": c, "q": q, "y": float(bool(ahead)), "drop": bool(during)})
df = pd.DataFrame(rows).set_index(["q", "cty"])
g = gap.stack().rename("gap")
g.index.names = ["q", "cty"]
df = df.join(g)
# features: lagged LAG quarters for publication delay; 12-quarter change; global average gap
LAG = 2  # quarters of publication delay for the BIS gap
lagged = gap.shift(LAG)
feat = pd.DataFrame({
    "gap_lag": lagged.stack(),
    "dgap12": (lagged - lagged.shift(12)).stack(),
    "global_gap": lagged.mean(axis=1).reindex(lagged.index).pipe(
        lambda m: pd.DataFrame({c: m for c in gap.columns})).stack(),
})
feat.index.names = ["q", "cty"]
df = df.join(feat)
df = df[~df["drop"]].dropna(subset=["gap_lag"])
df["t"] = [q.year * 4 + q.quarter - 1 for q in df.index.get_level_values("q")]
# bootstrap clusters: crises that start together are one cluster (a wave), because simultaneous
# crises (e.g. 13 countries in 2007-08) are not independent; calm quarters by country-decade.
def _wave(y):
    return "1976-85" if y <= 1985 else "1986-95" if y <= 1995 else "1996-2002" if y <= 2002 else "2007-08"


def _cluster(q, c):
    for y in CRISES[c]:
        st = pd.Period(f"{y}Q1", "Q")
        if 0 < (st - q).n <= H:
            return f"wave-{_wave(y)}"
    return f"{c}-calm-{q.year // 10}"


df["cluster"] = [_cluster(q, c) for q, c in df.index]
starts = sorted(pd.Period(f"{y}Q1", "Q") for c in gap.columns for y in CRISES[c]
                if gap[c].first_valid_index() is not None and gap[c].first_valid_index() < pd.Period(f"{y}Q1", "Q"))

F = ["gap_lag", "dgap12", "global_gap"]
models = {
    "credit_gap_only": lambda: E.RawScore("gap_lag"),
    "logit_gap": lambda: E.logit(["gap_lag"]),
    "logit_3": lambda: E.logit(F),
    "gbm_3": lambda: E.gbm(F, min_child_samples=30),
}
q_year = df.index.get_level_values("q").year
q_str = df.index.get_level_values("q").astype(str)
info = {"countries": int(df.index.get_level_values("cty").nunique()), "rows": int(len(df)),
        "positive_rows": int(df["y"].sum()), "crisis_episodes_with_prior_gap_data": len(starts),
        "lag_quarters": LAG, "gates": {}}
tabs = []
# Real-time scoring starts once training holds MIN_TRAIN_CRISES resolved crises. 20 is infeasible
# (the 20th crisis with prior gap data starts in 2008). 10 gives a 2007-08-only test; 6 adds the 1990s.
for MIN_TRAIN_CRISES in (6, 10):
    first_year = (starts[MIN_TRAIN_CRISES - 1] + H).year + 1
    ew = {k: E.expanding_window(df, m, F, start_year=first_year, gap=H, per_year=4, min_pos=5)
          for k, m in models.items()}
    mask = np.ones(len(df), bool)
    for v in ew.values():
        mask &= ~np.isnan(v.to_numpy())
    tab = pd.DataFrame({k: E.metrics(df["y"][mask], v[mask].to_numpy()) for k, v in ew.items()}).T
    wy = [E.within_auc_or_nan(df["y"][mask], ew[k][mask], q_year[mask]) for k in tab.index]
    wq = [E.within_auc_or_nan(df["y"][mask], ew[k][mask], q_str[mask]) for k in tab.index]
    tab["auc_within_year"], tab["pairs_within_year"] = zip(*wy)
    tab["auc_within_quarter"], tab["pairs_within_quarter"] = zip(*wq)
    tab = tab.join(E.cluster_bootstrap(df["y"][mask].to_numpy(), {k: v[mask].to_numpy() for k, v in ew.items()},
                                       df["cluster"][mask].to_numpy(), baseline="credit_gap_only"))
    tab.insert(0, "min_train_crises", MIN_TRAIN_CRISES)
    tab.insert(1, "first_test_year", first_year)
    tabs.append(tab)
    pos_clusters = df.loc[mask & (df["y"] == 1).to_numpy(), "cluster"].value_counts().to_dict()
    info["gates"][MIN_TRAIN_CRISES] = {"first_test_year": first_year, "test_rows": int(mask.sum()),
                                       "test_pos": int(df["y"][mask].sum()),
                                       "positive_rows_by_wave": {k: int(v) for k, v in pos_clusters.items()}}
tab = pd.concat(tabs)

waves = {"1988-92": (1986 * 4, 1992 * 4 + 3), "1994-98": (1993 * 4, 1998 * 4 + 3),
         "2007-08": (2004 * 4, 2009 * 4 + 3)}
lowo = {k: E.leave_one_wave_out(df, m, F, waves, gap=H) for k, m in models.items()}
m2 = ~np.isnan(lowo["logit_gap"].to_numpy())
ltab = pd.DataFrame({k: E.metrics(df["y"][m2], v[m2].to_numpy()) for k, v in lowo.items()}).T

tab.to_csv(os.path.join(OUT, "country_expanding_window.csv"))
ltab.to_csv(os.path.join(OUT, "country_leave_one_wave_out.csv"))
json.dump(info, open(os.path.join(OUT, "country_report.json"), "w"), indent=2)
pd.set_option("display.width", 220)
print(json.dumps(info, indent=1)); print(tab.round(3).to_string()); print(ltab.round(3).to_string())
