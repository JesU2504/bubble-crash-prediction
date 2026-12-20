# How the analysis works

This page walks through the method from the raw data to the scores. It assumes you know basic statistics
and what a logistic regression is, but nothing about finance.

## 1. The data

The main data set is Kenneth French's "49 industry portfolios". French sorts every US-listed stock into one of 49
industries (Chips, Software, Oil, Banks, Toys and so on) and publishes the monthly return of each industry,
weighted by company size, from July 1926 onwards. The same files give the number of firms in each industry, the
average firm size, and the industry's book-to-market ratio, which is a rough valuation measure (a low value means
the industry is expensive compared with the accounting value of its companies).

We turn the returns into a price index for each industry and work with one row per industry per month. That
gives about 49 x 1,200 = 60,000 rows. We only keep industries with at least 10 firms, because an "industry" of
two or three companies behaves like a single stock.

## 2. What counts as a bubble and what counts as a crash

We follow Greenwood, Shleifer and You (2019).

- Run-up: in a given month, the industry's return over the past 24 months beats the market's by at least 50
  percentage points. The paper uses a stricter rule (at least 100%). We use the looser one for the models
  because the strict rule leaves too few cases, but we check the strict rule when we replicate the paper.
- Crash: at some point in the following 24 months, the industry's price is at least 40% below its level in
  that month.

So every run-up month gets a yes/no label: did a crash follow? There are 2,374 run-up months with at least 10 firms.
For 1,995 of them, from 1955 to 2024, we can make a real-time prediction (next section), and 323 of those crashed.

A long run-up covers many consecutive months, so neighbouring rows are not independent. This matters a lot
later. The 323 crash months come from only about 64 separate crashes, and those cluster in a handful of
market-wide sell-offs.

## 3. Warning signs (features)

All features use only information available at the end of the month in question.

| Feature | Plain meaning |
|---|---|
| `r24` | Industry return over the past 24 months |
| `net24` | Same, minus the market's return |
| `r60` | Return over the past 5 years |
| `accel` | Is the rise speeding up? (last 12 months' return minus the 12 months before) |
| `vol24` | How bumpy the returns were over 24 months (volatility) |
| `dvol` | Change in volatility over the last year |
| `issue24` | Growth in the industry's total market value that isn't explained by price gains, a rough proxy for new shares and new listings |
| `dfirms24` | Growth in the number of firms in the industry |
| `log_bm` | Book-to-market ratio (valuation) |
| `log_cape`, `ecy` | How expensive the whole US market is (Shiller's CAPE and excess CAPE yield) |
| `term` | Long-term minus short-term interest rate |
| `mkt24` | The whole market's 24-month return |

The last four are the same for every industry in a given month. They can help say *when* crashes are likely,
but not *which* industry will crash.

## 4. Testing without peeking at the future

The most important rule: a model may only learn from data it could have had at the time.

We use an **expanding window**. To make predictions for, say, 1980, the model is trained on all run-up months up
to the end of 1977, refitted, and then used to score every run-up month in 1980. Then we move to 1981 and
retrain. The two-year gap is there because a run-up month's label (crash or not) is only known 24 months later.
Training on 1979 data would mean using outcomes from 1980 and 1981, which is exactly what we are trying to predict.

Predictions start in 1955, so the first model learns from nearly 30 years of history.

Randomly splitting rows into training and test sets, which is the default in most ML tutorials, would be
wrong here. Neighbouring months of the same run-up are nearly identical, so a random split puts almost the same
row in both sets and makes every model look excellent.

## 5. How we score the models

**AUC.** For every pair of one crashed and one non-crashed run-up month, check whether the model gave the
crashed one a higher score. AUC is the share of pairs it gets right. 0.5 is a coin flip and 1.0 is perfect.

**Within-year AUC** (our main measure) only compares pairs from the same calendar year. We use it because the
overall crash rate swings a lot between years. A model can get a high ordinary AUC just by giving everything a
high score in 1969 and 2000 without being able to tell industries apart. Within-year AUC asks the harder and more
useful question: in a given year, does the model pick out the industries that will crash?

**Brier skill** measures whether the predicted probabilities are accurate (does "30% chance" mean 30% of
those cases crash?). Above zero is better than always predicting the historical crash rate.

**Bootstrap share.** We resample whole years with replacement many times and count how often a model beats the
simple model. This tells you how much a difference depends on a few lucky years. It is not a p-value.

## 6. The models

- Simple model (the baseline): logistic regression on `r24` only.
- Elastic net: logistic regression on all features, with a penalty that shrinks weak features towards zero.
- Gradient boosting (LightGBM): many small decision trees added together, which can pick up interactions and
  thresholds. Kept shallow (depth 2) because the data is small.
- Variants of these: tuned penalties, calibrated probabilities, versions without the market-wide features.

## 7. Extra tests

- Results by era: the same scores split into 1955-79, 1980-95, 1996-2002 and 2003-24.
- Frozen-model tests: train only on run-ups up to the end of 1992 (whose outcomes were known by the end of
  1994), freeze the model, and see whether it flags the dot-com tech industries in 1995-2002 without also flagging
  lots of other industries. The same test is done for the 1973-74 crash, with a model trained on run-ups up to 1968
  and scored on 1971-75.
- Crash-start model: within each run-up, predict whether the fall will pass 40% in the *next month*.
  This is a much shorter-range question than the main one.
- Investing-rule test: an equal-weighted portfolio of all industries that drops the ones each model flags,
  compared with holding everything (`run_strategy.py`).
- Country check: a separate, smaller analysis of whether the BIS credit-to-GDP gap (how far lending has run
  ahead of the economy) warns of banking crises in 43 countries.

## 8. Pre-registration

After the first round of results, every new attempt to beat the simple model followed rules written down before
running it. The rules fixed which models to try, chose them using 1955-2002 only, scored 2003-2024 once at the
end, and set the bar in advance: at least 0.03 better in within-year AUC in both periods. These files are in
`docs/preregistration-*.md` and `docs/investing-rule-test.md`. Every model version we scored is listed in
`results/improve/try_log.csv`.

We did this because after trying many models, one of them will look good by chance. Writing the rules down
first is the simplest protection against fooling ourselves. One honest caveat: the 2003-2024 period had already
been looked at in the earlier, exploratory results, so it is not a fully untouched test set.
