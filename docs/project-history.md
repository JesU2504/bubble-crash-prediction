# Project history

This is what we did, in order, and what each step showed. Numbers are within-year AUC for 1955-2024 unless
stated otherwise (see [how-it-works.md](how-it-works.md) for what that means). The simple model, a logistic
regression on the 24-month return, scores 0.76 throughout.

## 1. Replicating the paper

We started by checking that our data and definitions reproduce Greenwood, Shleifer and You (2019). With their
strict run-up rule, industries with at least 10 firms, and crashes measured from the highest point after the
run-up, we find 41 run-ups and 19 crashes for 1928-2012. The paper reports 40 and 21. The small gap is expected:
the Ken French files are updated every year, and we use total returns (including dividends) where the paper uses
price returns. Output: `results/replication_grid.csv`.

## 2. First models

We compared the simple model with an elastic net and gradient boosting, all trained on the expanding window.
At first the machine-learning models looked better on ordinary AUC. A closer look showed that most of that edge
came from timing: they had learned that crashes are more likely when the whole market is expensive, which raises
every industry's score at once. When we only compared industries within the same year, the edge disappeared.
That is why within-year AUC became the main measure.

| Model | Within-year AUC |
|---|---|
| Simple model (24-month return) | 0.76 |
| Elastic net, all features | 0.70 |
| Elastic net, without market-wide features | 0.72 |
| Gradient boosting | 0.59 |
| Elastic net, tuned in every refit | 0.63 |
| Gradient boosting, tuned in every refit | 0.61 |

Calibrating the probabilities did not help either. Output: `results/industry_expanding_window.csv`.

## 3. Looking closer

Split by era (`results/industry_by_era.csv`), the models that use market valuation do badly in 1980-95, a period
when the US market was expensive but industries kept rising. Gradient boosting is only ahead after 2003.

In the dot-com test (`results/industry_frozen_tests.csv`), a model trained only on run-ups up to 1992 flagged 3 of
the 4 tech run-ups that later crashed and none that didn't. The richer models caught all 4, but outside tech they
raised about ten false alarms for each extra crash caught. Trained on run-ups up to 1968, the richer models flagged
none of the 1973-74 crashes.

The crash-start model (`results/industry_hazard.csv`) is the one place where gradient boosting did beat a simple
benchmark. Asked whether a run-up's fall would pass 40% in the next month, it scored an AUC of 0.94 against 0.85 for
a momentum model. That rests on only 38 such months, and it is a much easier, shorter-range question.

## 4. Ideas to improve the models

We tested several ideas, 11 model versions in all: ranking industries against each other within each month, predicting the
size of the fall instead of crash/no crash, adding relative valuation, adding market breadth (how many industries
are in a run-up at once), and averaging models. None beat the simple model.

## 5. First pre-registered attempt

We wrote down two candidates and a success rule before running anything (`docs/preregistration-1.md`):
a ridge model predicting the size of the fall, and the simple model plus relative valuation. Both were chosen
on 1955-2002 and tested once on 2003-2024.

| Model | 1955-2002 | 2003-2024 |
|---|---|---|
| Simple model | 0.759 | 0.744 |
| Ridge on size of fall | 0.760 | 0.747 |
| Simple model + relative valuation | 0.761 | 0.765 |

The bar was +0.03 in both periods. Neither came close. Output: `results/improve/`.

## 6. Why the models fail

A closer diagnosis turned up four reasons.

First, there is little room to improve. Even an elastic net trained and tested on the same years, which is
cheating in the model's favour, beats the simple model by only 0.01.

Second, most crashes are market-wide. 59% of crash months fall in periods when the whole market dropped 25% or
more. In those, the industries that fall furthest are mostly the ones that rose furthest, which is exactly what the
simple model measures.

Third, the other signals flip. High volatility went with fewer crashes before 1955 and more crashes after 1980.
New share issuance and growth in firm numbers flip too. Only the run-up size points the same way in every era.

Fourth, a few years dominate. 1968 alone provides 43% of all the within-year comparisons, so the scores rest on a
small number of years.

It also found two problems in the data. The issuance measure mostly picks up firms being moved between industries
when Ken French re-sorts them every July. And the firm-count measure jumps when the database added AMEX (1963) and
Nasdaq (1973) stocks.

## 7. What other researchers do

We read the main papers on predicting bubbles and crashes. In short:

- Greenwood, Shleifer and You (2019) never test their signals in real time.
- "Measuring Market Froth" (Bhargava, Greenwood and Guidi, State Street) looks at about 400 sectors in about 80
  countries and finds volatility is the strongest predictor of future falls.
- Bluwstein and co-authors (ECB Working Paper 2614, 2021) find that machine learning beats logistic regression for
  banking crises under cross-validation, but the difference is not significant when they forecast in real time.
  That matches what we see.
- Papers that report near-perfect ML results usually split the data randomly, which leaks information between
  neighbouring months.

The best extra signals in the literature (trading volume, firm age, clean issuance data) need the CRSP database,
which costs money and wasn't available to us.

## 8. Second pre-registered attempt: cleaned data

We fixed the data problems from step 6, added a count of new all-time highs (from the Froth paper), dropped the
market-wide features, and trained a Froth-style model on all industries instead of only run-ups
(`docs/preregistration-2.md`).

| Model | 1955-2002 | 2003-2024 |
|---|---|---|
| Simple model | 0.759 | 0.744 |
| Froth-style model, cleaned data | 0.706 | 0.817 |

Better after 2003, worse before, so it fails the rule again. A check afterwards found that our "cleaned" issuance
measure was still flawed: it mostly picked up dividends and delistings. Without it the model roughly ties the simple
model (0.773 against 0.757) but still would not pass. Output: `results/clean/`.

This step also explained the Froth paper's volatility finding. Across all industries, volatility does rank crash
risk well (0.71). But that is mostly because volatile industries swing more and cross a fixed 40% line more
often. Within run-ups, the size of the run-up is what matters.

## 9. Using the scores to invest

Last, we asked whether the scores are useful even if they can't beat the simple model
(`docs/investing-rule-test.md`). We built an equal-weighted portfolio of all industries from 1956 to 2024 and
dropped the ones each rule flagged.

- Avoiding every run-up hurt, because run-ups kept rising on average.
- The industries flagged by the simple model did 0.6% a month worse than the portfolio. The ones flagged by the
  early-warning model did 1.3% a month worse.
- Because each rule drops less than 2% of the portfolio at a time, the effect on the whole portfolio is tiny
  (about 0.1 to 0.2 percentage points a year, before trading costs).

## 10. Side analysis: banking crises

Separately, we checked whether the BIS credit-to-GDP gap warns of systemic banking crises in 43 countries, using
crisis dates from Laeven and Valencia (2026). The gap on its own ranks crisis risk with an AUC of about 0.74. But
the data only allows a real-time test from about 2001, which covers essentially one crisis wave (2007-08). Treat it
as a case study, not a general result. Output: `results/country_*.csv`.

## Where AI-related industries stood in October 2026

Of the AI-related industries, only Hardware was in a run-up in the latest data. Its score sat at the 81st to 91st
percentile of past run-up months, depending on the model (`results/ai_industries_2026-10.csv`). This is a
ranking against history, not a probability, and given everything above it should be read with caution.
