"""Shared model zoo, leakage-safe splits and metrics. Every model is scored by the same code."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# scikit-learn 1.10 warns on every LogisticRegression(C=...) call that C will be renamed; the results are the same.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


# ------------------------------------------------------------------ models
class RawScore:
    """'Model' that just returns one feature as the score (e.g. the credit gap alone)."""
    def __init__(self, col): self.col = col
    def fit(self, X, y): return self
    def predict_proba(self, X):
        s = X[self.col].to_numpy(float)
        s = np.nan_to_num(s, nan=np.nanmedian(s))
        return np.c_[-s, s]  # rank-only; not a probability (Brier not meaningful)



def logit(cols=None, C=1e6):
    """Plain logit (huge C = no penalty). Imputation and scaling are fitted on training data only."""
    return Subset(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=C, max_iter=2000)), cols)


def enet(cols=None, C=0.1, l1_ratio=0.5, max_iter=5000, tol=1e-4):
    return Subset(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=C, l1_ratio=l1_ratio,
                                                   solver="saga", max_iter=max_iter, tol=tol)), cols)


def gbm(cols=None, **kw):
    params = dict(n_estimators=300, learning_rate=0.03, max_depth=2, num_leaves=4,
                  min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, verbose=-1, random_state=0)
    params.update(kw)
    return Subset(LGBMClassifier(**params), cols)


class Subset:
    def __init__(self, model, cols): self.model, self.cols = model, cols
    def _x(self, X): return X if self.cols is None else X[self.cols]
    def fit(self, X, y):
        self.model.fit(self._x(X), y); return self
    def predict_proba(self, X): return self.model.predict_proba(self._x(X))


class Calibrated:
    """Platt-calibrate a model inside each refit, without looking ahead.

    The base model is fitted on the training rows up to `recent_years` + `gap` before the end of the
    window; a lightly penalised one-variable logit (C=1) then maps its scores to probabilities on the
    most recent `recent_years` of the window. The same early model is used for prediction, so the
    scores the map was fitted on and the scores it is applied to come from one model."""
    def __init__(self, model, time_col="t", recent_years=10, gap=24, per_year=12, C=1.0):
        self.model, self.time_col, self.gap, self.C = model, time_col, gap, C
        self.recent = recent_years * per_year

    def fit(self, X, y):
        t = X[self.time_col].to_numpy()
        cut = t.max() - self.recent
        early, late = t <= cut - self.gap, t > cut
        y = np.asarray(y)
        self.platt = None
        if early.sum() > 50 and len(np.unique(y[early])) == 2 and len(np.unique(y[late])) == 2:
            self.model.fit(X[early], y[early])
            s = _logit(self.model.predict_proba(X[late])[:, 1])
            self.platt = LogisticRegression(C=self.C).fit(s.reshape(-1, 1), y[late])
        else:  # too little history to calibrate: plain model
            self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, 1]
        if self.platt is not None:
            p = self.platt.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return np.c_[1 - p, p]


class Tuned:
    """Nested time-series tuning: pick a candidate by log-loss on the last `val_years` of the
    training window (with a `gap` purge before it), then refit the winner on the whole window."""
    def __init__(self, candidates, time_col="t", val_years=10, gap=24, per_year=12):
        self.candidates, self.time_col, self.gap = candidates, time_col, gap
        self.val = val_years * per_year

    def fit(self, X, y):
        from sklearn.metrics import log_loss
        t = X[self.time_col].to_numpy(); y = np.asarray(y)
        cut = t.max() - self.val
        tr, va = t <= cut - self.gap, t > cut
        best, self.choice = None, 0
        if tr.sum() > 50 and len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2:
            for i, make in enumerate(self.candidates):
                p = make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
                loss = log_loss(y[va], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
                if best is None or loss < best:
                    best, self.choice = loss, i
        self.model = self.candidates[self.choice]().fit(X, y)
        return self

    def predict_proba(self, X): return self.model.predict_proba(X)


class _Shift:
    """Intercept-only recalibration: moves the log-odds by a constant, keeps the ranking."""
    def __init__(self, off): self.off = off
    def predict_proba(self, s):
        q = 1 / (1 + np.exp(-(s[:, 0] + self.off))); return np.c_[1 - q, q]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ splits
def month_num(idx_dates) -> np.ndarray:
    return np.array([d.year * 12 + d.month - 1 for d in idx_dates])


def expanding_window(df, make_model, feats, time_col="t", start_year=1960, end_year=None,
                     gap=24, step_years=1, min_pos=10, per_year=12):
    """Retrain every `step_years`; train only on rows whose label was fully observed before
    the test block starts (t <= test_start - gap). Returns out-of-sample predictions."""
    t = df[time_col].to_numpy()
    years = t // per_year
    end_year = end_year or years.max()
    preds = pd.Series(np.nan, index=df.index)
    for y0 in range(start_year, end_year + 1, step_years):
        test = (years >= y0) & (years < y0 + step_years)
        train = t <= y0 * per_year - gap
        if test.sum() == 0 or df.loc[train, "y"].sum() < min_pos or df.loc[train, "y"].nunique() < 2:
            continue
        cols = feats + [time_col]
        m = make_model().fit(df.loc[train, cols], df.loc[train, "y"])
        preds[test] = m.predict_proba(df.loc[test, cols])[:, 1]
    return preds


def leave_one_wave_out(df, make_model, feats, waves, time_col="t", gap=24):
    """Hold out each crisis-wave window; purge `gap` periods either side from training."""
    t = df[time_col].to_numpy()
    preds = pd.Series(np.nan, index=df.index)
    for name, (a, b) in waves.items():
        test = (t >= a) & (t <= b)
        train = (t < a - gap) | (t > b + gap)
        if test.sum() == 0:
            continue
        cols = feats + [time_col]
        m = make_model().fit(df.loc[train, cols], df.loc[train, "y"])
        preds[test] = m.predict_proba(df.loc[test, cols])[:, 1]
    return preds


# ------------------------------------------------------------------ metrics
def metrics(y, p):
    ok = ~np.isnan(p)
    y, p = np.asarray(y)[ok], np.asarray(p)[ok]
    out = {"n": len(y), "pos": int(y.sum())}
    if len(np.unique(y)) < 2:
        return out
    out.update(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), base=y.mean())
    if p.min() >= 0 and p.max() <= 1:
        out["brier"] = brier_score_loss(y, p)
    return out


def within_group_auc(y, p, groups):
    """AUC counting only positive-negative pairs from the same group (e.g. same month).
    Measures cross-sectional ranking skill, free of market-timing effects."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)}).dropna()
    num = den = 0.0
    for _, s in d.groupby("g"):
        npos = s["y"].sum(); nneg = len(s) - npos
        if npos == 0 or nneg == 0:
            continue
        pairs = npos * nneg
        num += roc_auc_score(s["y"], s["p"]) * pairs
        den += pairs
    return num / den if den else np.nan, int(den)


def within_auc_or_nan(y, p, groups, min_pairs=50):
    """within_group_auc, but NaN when it rests on fewer than `min_pairs` comparisons."""
    a, n = within_group_auc(y, p, groups)
    return (a if n >= min_pairs else np.nan), n


def brier_skill(y, p, ref):
    """1 - Brier(model)/Brier(reference); reference is e.g. the real-time training base rate."""
    y = np.asarray(y); return 1 - np.mean((np.asarray(p) - y) ** 2) / np.mean((np.asarray(ref) - y) ** 2)


def reliability(y, p, bins=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).dropna()
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    return d.groupby("bin", observed=True).agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


def cluster_bootstrap(y, preds: dict, clusters, n=1000, seed=0, baseline=None):
    """Bootstrap over clusters (episodes or crisis waves), not single rows, because
    neighbouring months are near-copies. Returns AUC CIs and paired deltas vs the baseline."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx_by = {c: np.flatnonzero(clusters == c) for c in uniq}
    res = {k: [] for k in preds}
    deltas = {k: [] for k in preds if k != baseline}
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx_by[c] for c in pick])
        if len(np.unique(y[ii])) < 2:
            continue
        aucs = {k: roc_auc_score(y[ii], np.asarray(p)[ii]) for k, p in preds.items()}
        for k, a in aucs.items():
            res[k].append(a)
            if baseline and k != baseline:
                deltas[k].append(a - aucs[baseline])
    out = {}
    for k, v in res.items():
        lo, hi = np.percentile(v, [5, 95])
        row = {"auc_lo90": lo, "auc_hi90": hi}
        if baseline and k != baseline:
            d = np.array(deltas[k])
            # share of resamples where the model beats the baseline (not a p-value)
            row.update(d_vs_base=d.mean(), share_resamples_better=(d > 0).mean())
        out[k] = row
    return pd.DataFrame(out).T
