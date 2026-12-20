# Pre-registration 2: cleaned data and a "Measuring Market Froth" style model

Written 2026-12-20, about 14:14 UTC, before any of the runs below (the dev and final runs finished at 14:16 UTC; an earlier draft wrongly said 14:20). Background: steps 6 to 8 of
[project-history.md](project-history.md), including the literature search (Bhargava, Greenwood & Guidi,
"Measuring Market Froth"). Free data only (no CRSP/WRDS access). "Baseline" means the simple model.

## Fixed setup (unchanged from v1)
- Scoring sample: relaxed run-up months (net 24-month return >= 50%), >= 10 firms. Label y: drawdown >= 40%
  from the current level within 24 months.
- Expanding window: refit yearly, train only on rows with t <= test start - 24 months.
- Primary metric: within-year AUC on the scoring sample.
- Development: test years 1955-2002. Final test: 2003-2024, scored once (already seen in earlier era tables; stated openly).
- Baseline: logit on r24.

## Data cleaning (defined before any run)
1. **Clean issuance `iss24c`:** monthly residual = change in log market cap (start of month t to t+1) minus that
   month's log return, with the timing fixed (Ken French firm size is measured at the start of the month).
   July residuals are set to zero (89% of the residual variance is the annual July reclassification). Summed over 24 months.
2. **Firm-share change `dshare24`:** 24-month change in log(industry firm count / all firms), removing the
   AMEX (1963) and Nasdaq (1973) jumps that hit every industry.
3. **New-highs count `peaks24`:** number of the last 24 months in which the industry hit a new all-time high (Froth paper).
4. **Relative valuation `relval`:** log B/M minus the cross-industry mean that month (as in v1).
5. **Dropped:** market-state features (log CAPE, excess CAPE yield, term spread, market 24m return) because they are
   the same for every industry in a month and flip sign between eras.
6. **Extreme values:** every feature winsorized at the 1st/99th percentile of the training rows, then median-imputed and standardized.

Cleaned feature set: r24, accel, vol24, dvol, iss24c, dshare24, relval, peaks24.

## Candidates (family C, 4 variants)
- **C1 froth:** ridge (alpha 10) predicting the later drawdown size (1 - fwd_min), trained on **all** industry-months
  with >= 10 firms, each year weighted equally. A logit on the run-up training rows maps the score to a probability.
- **C2 clean-logit:** L2 logit (C = 0.1) on the binary label, trained on run-up months only, each episode weighted
  equally, borderline drawdowns (35-45%) dropped from training only.
- **C3 froth-minimal:** as C1 with only r24, vol24, iss24c, peaks24.
- **C4 froth-strong-penalty:** as C1 with alpha 100.

The variant with the highest within-year AUC on 1955-2002 goes to the final test (ties: lower index).

## Success rule (unchanged from v1; all must hold)
1. Within-year AUC >= 0.03 above the baseline in both 1955-2002 and 2003-2024.
2. Beats the baseline in >= 80% of 300 year-bootstrap resamples over 1955-2024.
3. Brier skill vs climatology no worse than the baseline's over 1955-2024.

## Secondary (descriptive, not part of the rule)
Within-year AUC of C1 vs an r24 ranking on **all** industries (the Froth paper's setting).

## Count of tries
About 32 non-baseline variants scored before this note. This adds at most 4.

---
## Result (added after the runs, 2026-12-20 14:16 UTC)
Development (within-year AUC, 1955-2002): baseline 0.759; C1 0.706; C2 0.678; C3 0.438; C4 0.675. C1 was picked.

Final:
| | 1955-2002 | 2003-2024 | 1955-2024 | Brier skill 1955-2024 |
|---|---|---|---|---|
| Baseline (r24 logit) | 0.759 | 0.744 | 0.757 | 0.119 |
| C1 Froth-style, cleaned features | 0.706 | 0.817 | 0.719 | 0.052 |

C1 beat the baseline in 16% of year resamples. **Verdict: the baseline wins.** C1 is better only after 2003, the same
era split seen in every earlier attempt.

Secondary (all industries, the Froth paper's setting, 1955-2024): volatility alone 0.705, C1 0.655, 24-month return 0.552.
So across all industries volatility is the crash signal (as the Froth paper finds), but inside run-ups the size of the
run-up is. A model trained on all industries learns the volatility pattern and transfers poorly to run-ups.
