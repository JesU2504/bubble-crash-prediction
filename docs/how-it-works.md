# Method

This page explains the method. It assumes basic statistics and logistic regression, but no finance background.

## Data

Kenneth French publishes monthly returns for 49 US industries (Chips, Software, Oil, Banks and so on) from July
1926, with each industry's number of firms, average firm size and book-to-market ratio. Book-to-market is a rough
valuation measure: a low value means the industry is expensive relative to its companies' accounting value.

We turn the returns into a price index and work with one row per industry per month. Industries with fewer than
10 firms are left out, because they behave like single stocks. The datasets are described in
[../data/README.md](../data/README.md).

## Run-ups and crashes

The definitions follow Greenwood, Shleifer and You (2019).

A run-up month is one where the industry's 24-month return beats the market's by at least 50 percentage points.
The paper uses 100 points. The pre-registration files call these the "relaxed" and "strict" rules. We use the
strict rule only to replicate the paper, and the relaxed one for the models, which need more cases.

A run-up month is labelled a crash if the industry's price falls at least 40% below that month's level at some
point in the next 24 months. For the replication we follow the paper and measure the 40% from the highest price
reached after the run-up instead.

There are 2,374 labelled run-up months. Real-time predictions cover 1,995 of them (1955-2024), of which 323
crashed. Neighbouring months of the same run-up are nearly identical, so the data holds far fewer independent
cases than the row count suggests. Over 90% of the 323 crash months fall in six periods: 1967-69, 1972-73,
1980-81, 1999-2001, 2007-08 and 2020-22.

## Features

Each feature uses only information available at the end of its month.

| Feature | Meaning |
|---|---|
| `r24` | Return over the past 24 months |
| `net24` | `r24` minus the market's return |
| `r60` | Return over the past 5 years |
| `accel` | Last 12 months' return minus the 12 months before |
| `vol24` | Volatility over 24 months |
| `dvol` | Change in volatility over the last year |
| `issue24` | Growth in total market value not explained by price, a proxy for new shares and listings |
| `dfirms24` | Growth in the number of firms |
| `log_bm` | Book-to-market ratio |
| `log_cape`, `ecy` | Valuation of the whole US market (Shiller CAPE, excess CAPE yield) |
| `term` | 10-year minus 1-month interest rate |
| `mkt24` | Market return over 24 months |

The last four take the same value for every industry in a month, so they can only help with timing, not with
picking which industry crashes.

## Train and test over time

A model may only learn from data it could have had at the time. Predictions for each year come from a model
refitted on all run-up months that ended at least two years earlier. For 1980, for example, training stops at the
end of 1977, because a month's label is only known 24 months later. The first predictions are for 1955.

A random train/test split would put almost identical neighbouring months on both sides and make every model look
far better than it is.

## Scoring

AUC is the share of (crashed, not crashed) pairs where the model gives the crashed one the higher score. 0.5 is
chance, 1.0 is perfect.

Our main measure, within-year AUC, only counts pairs from the same year. The crash rate swings a lot between
years, and an ordinary AUC rewards a model for raising every score in a bad year even if it can't tell industries
apart.

Brier skill compares the predicted probabilities with what happened. Above zero means better than always
predicting the historical crash rate (the pre-registration files call this "skill vs climatology").

To see how much a difference depends on a few years, we resample whole years with replacement and count how
often each model beats the one-variable model. This share is not a p-value.

## Models

- Logistic regression on `r24` alone. This is the benchmark every other model is compared with.
- Elastic net: logistic regression on all features, with a penalty that shrinks weak features towards zero.
- Gradient boosting (LightGBM) with depth-2 trees, kept small because the data is small.
- Variants: tuned (penalty or tree depth chosen on recent data in each refit), calibrated (probabilities rescaled
  on the last ten years so that a 30% prediction means about 30% crash), and versions without the market-wide
  features.

## Other tests

- Results split into 1955-79, 1980-95, 1996-2002 and 2003-24.
- Frozen models: one trained on run-ups up to 1992 (outcomes known by 1994) scores the 1995-2002 tech run-ups and
  everything else; one trained on run-ups up to 1968 scores 1971-75.
- One-month-ahead warning: within each run-up, will the fall pass 40% next month? The comparison model here is a
  logistic regression on months since the run-up began, `accel` and `r24`, called the momentum model.
- Portfolio test: an equal-weighted portfolio of all industries that drops the ones a model flags
  (`run_strategy.py`). It reports the Sharpe ratio (average return above the T-bill rate divided by volatility)
  and the maximum drawdown (largest fall from a previous high).
- Country analysis: does the BIS credit-to-GDP gap warn of banking crises in 43 countries?

## Pre-registration

Because something will look good by chance after enough tries, each attempt after the first round followed rules
written down before running it: which models to try, choosing on 1955-2002 only, a single test on 2003-2024, and a
pass mark of +0.03 within-year AUC in both periods. The rules are in `docs/preregistration-1.md`,
`docs/preregistration-2.md` and `docs/investing-rule-test.md`, and every version scored in those attempts is logged
in `results/improve/try_log.csv`. The 2003-2024 period had been seen in earlier exploratory results, so it is not a
completely untouched test set.
