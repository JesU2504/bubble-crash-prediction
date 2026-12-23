# Project history

What we did, in order. Numbers are within-year AUC for 1955-2024 unless stated (see [how-it-works.md](how-it-works.md)).
The one-variable model, a logistic regression on the 24-month return, scores 0.76.

## 1. Replication

With the paper's strict run-up rule, at least 10 firms, and crashes measured from the peak after the run-up, we
count 41 run-ups and 19 crashes for 1928-2012. The paper has 40 and 21. The Ken French files are revised every
year, and our returns include dividends while the paper's don't. (`results/replication_grid.csv`)

## 2. First model comparison

On ordinary AUC the machine-learning models looked better. Most of that came from timing: they learned that
crashes are more likely when the whole market is expensive, which raises every industry's score together. Within
a year the advantage disappeared, which is why within-year AUC became the main measure.

| Model | Within-year AUC |
|---|---|
| Logistic regression on `r24` | 0.76 |
| Elastic net, all features | 0.70 |
| Elastic net, no market-wide features | 0.72 |
| Gradient boosting | 0.59 |
| Elastic net, tuned | 0.63 |
| Gradient boosting, tuned | 0.61 |

Calibration did not improve the ranking and made the probabilities less accurate.
(`results/industry_expanding_window.csv`)

## 3. Eras, frozen models, crash start

The models that use market valuation fail in 1980-95, when the market was expensive but industries kept rising.
Gradient boosting is ahead only after 2003. (`results/industry_by_era.csv`)

Trained on run-ups up to 1992, the one-variable model flagged 3 of the 4 dot-com tech run-ups that crashed and
none of the 3 that didn't. Elastic net and gradient boosting caught all 4, but among non-tech industries they
raised 10 false alarms, against 1 for the one-variable model. Trained on run-ups up to 1968, the one-variable
model caught 2 of the 5 crashes in 1971-75; elastic net and gradient boosting caught none.
(`results/industry_frozen_tests.csv`)

Asked whether a run-up's fall will pass 40% in the next month, gradient boosting reached an AUC of 0.94, against
0.85 for the momentum model described in how-it-works.md. This rests on 38 crash events in 28 different months. (`results/industry_hazard.csv`)

## 4. Quick improvement ideas

Eleven versions: ranking within each month, predicting the size of the fall, relative valuation, market breadth
and model averaging. None beat the one-variable model.

## 5. First pre-registered attempt

Two candidates, chosen on 1955-2002 and tested once on 2003-2024 (`docs/preregistration-1.md`):

| Model | 1955-2002 | 2003-2024 |
|---|---|---|
| Logistic regression on `r24` | 0.759 | 0.744 |
| Ridge on size of fall | 0.760 | 0.747 |
| `r24` + relative valuation | 0.761 | 0.765 |

The pass mark was +0.03 in both periods. Neither passed. (`results/improve/`)

## 6. Why the models fail

Even an elastic net trained and tested on the same years, which gives it an unfair advantage, beats the
one-variable model by only 0.01. The other features add almost nothing.

59% of crash months fall in periods when the whole market dropped 25% or more. In those, the industries that fall
furthest are mostly the ones that rose furthest, which `r24` already measures.

Other signals change direction. In 1930-54 data, high volatility went with fewer crashes; after 1980 it went with more, and
issuance and firm-count growth flip as well. Only run-up size points the same way in every era.

1968 alone supplies 43% of the within-year comparisons, so the scores rest on a few years.

Two features had data problems. Issuance mostly picked up firms moving between industries in Ken French's yearly
July re-sort. Firm-count growth jumps when AMEX (1963) and Nasdaq (1973) stocks enter the database.

## 7. Literature

Greenwood, Shleifer and You (2019) do not test their signals in real time. Bhargava, Greenwood and Guidi
("Measuring Market Froth", State Street) study about 400 sectors in 80 countries and find volatility the strongest
predictor. Bluwstein et al. (ECB Working Paper 2614, 2021) find machine learning beats logistic regression for
banking crises under cross-validation but not significantly in real-time forecasts, as we do. Papers reporting
near-perfect results usually split the data randomly. The strongest extra signals in this literature (trading
volume, firm age, clean issuance) need the paid CRSP database.

## 8. Second pre-registered attempt

We fixed the two data problems, added a count of new all-time highs, dropped the market-wide features, and built
a model like the one in "Measuring Market Froth": a ridge regression that predicts the size of the next fall,
trained on all industries rather than only run-ups (`docs/preregistration-2.md`):

| Model | 1955-2002 | 2003-2024 |
|---|---|---|
| Logistic regression on `r24` | 0.759 | 0.744 |
| Froth-style ridge model | 0.706 | 0.817 |

It failed again. A later check showed the rebuilt issuance measure mostly captured dividends and delistings;
without it the model roughly ties (0.773 against 0.757). (`results/clean/`)

Across all industries, volatility alone ranks crash risk at 0.71, which matches the Froth paper. Most of that is
scale: volatile industries cross a fixed 40% line more often. Within run-ups, run-up size is what matters.

## 9. Portfolio test

An equal-weighted portfolio of all industries, 1956-2024, dropping the ones each rule flags
(`docs/investing-rule-test.md`). Avoiding every run-up lowered returns, because run-ups kept rising on average.
In the months after being flagged, industries flagged by the one-variable model did 0.6% a month worse than the
portfolio, and those flagged by the one-month-ahead warning model did 1.3% worse. Each rule drops less than 2% of the portfolio at a time, so the whole portfolio
gains only 0.1 to 0.2 percentage points a year before trading costs. (`results/strategy/`)

## 10. Banking crises

The BIS credit-to-GDP gap ranks banking-crisis risk in 43 countries at about 0.74 AUC, using crisis dates from
Laeven and Valencia (2026). The real-time test only starts around 2001 and so covers one crisis wave, 2007-08.
(`results/country_*.csv`)

## AI-related industries, October 2026

Only Hardware was in a run-up. Its score was at the 81st to 91st percentile of past run-up months, depending on
the model. This is a ranking against history, not a probability. (`results/ai_industries_2026-10.csv`)
