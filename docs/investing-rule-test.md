# Rules for the investing-rule and early-warning tests

Written 2026-12-20, about 14:55 UTC, before any of these backtests were run. Thresholds and portfolios
below are fixed now and are not tuned afterwards.

## Universe and timing
- Ken French 49 value-weighted industries with at least 10 firms, monthly returns, January 1956 to December 2024.
- Equal-weighted portfolio across eligible industries, rebalanced every month.
- An industry's crash score from month t (computed from data up to the end of month t) decides whether it is held in month t+1.
  Early-warning scores already use only information from before the month they apply to.
- Industries a rule drops have their weight spread over the remaining industries (so every portfolio stays fully in stocks,
  and differences come from which industries are avoided, not from market timing).

## Portfolios
- **S0 Hold everything.**
- **S1 Avoid every run-up** (relaxed run-up flag: net-of-market 24-month return >= 50%).
- **S2 Baseline risk rule:** drop a run-up industry when the real-time baseline (logit on 24-month return) crash probability is >= 0.30
  (about twice the average crash rate of run-ups).
- **S3 Elastic-net risk rule:** as S2 with the elastic-net model (all features).
- **S4 Early warning, ML:** drop an industry in a month when the crash-start (hazard) gradient-boosting model's probability is >= 0.03
  (about five times the average monthly crash-start rate).
- **S5 Early warning, momentum benchmark:** as S4 with the momentum-only hazard benchmark.
All model scores come from the same expanding-window, real-time setup as the main results.

## What is reported
Annual return, volatility, Sharpe ratio (excess over T-bills), maximum drawdown, worst 12-month return, share of the
portfolio dropped on average; for 1956-2024, 1956-2002 and 2003-2024. Year-bootstrap share of resamples in which each rule's
return beats S0. For each crashed run-up, whether each rule was out of the industry before the 40% fall was complete.

A rule counts as useful if it has a higher Sharpe ratio and a smaller maximum drawdown than S0 in both 1956-2002 and 2003-2024.

---
## Results (added after the run, 2026-12-20)

Whole-portfolio differences are small, because each rule drops less than 2% of the portfolio on average
(one industry out of about 45). By the rule above, S2 and S3 technically count as useful, but in practice it is a tie: their Sharpe ratio is higher
by 0.001 to 0.005, and their maximum drawdown in 1956-2002 matches holding everything to five decimals (0.49195).
S4 and S5 fail because their maximum drawdown in 2003-2024 is very slightly larger (0.5281 vs 0.5276), even though S4 has
the highest Sharpe ratio in every period. S1 (avoid every run-up) is worse than holding everything.

| 1956-2024 | Annual return | Sharpe | Max drawdown | Share dropped | Resamples beating S0 |
|---|---|---|---|---|---|
| S0 hold everything | 11.1% | 0.469 | 52.8% | 0% | |
| S1 avoid every run-up | 10.8% | 0.456 | 51.7% | 5.7% | 6% |
| S2 baseline risk rule | 11.2% | 0.473 | 52.6% | 0.6% | 94% |
| S3 elastic-net risk rule | 11.1% | 0.471 | 52.6% | 1.7% | 53% |
| S4 early warning, ML | 11.3% | 0.477 | 52.8% | 0.7% | 100% |
| S5 early warning, momentum | 11.2% | 0.473 | 52.8% | 0.7% | 99% |

Added after the run (descriptive, not in the rules): how the dropped industry-months did compared with the
hold-everything portfolio in the same month (`results/strategy/dropped_months_relative_return.csv`).

| Rule | Industry-months dropped | Average return vs portfolio, per month |
|---|---|---|
| S1 avoid every run-up | 1,965 | +0.32% (run-ups kept rising on average) |
| S2 baseline risk rule | 225 | -0.61% |
| S3 elastic-net risk rule | 552 | -0.06% |
| S4 early warning, ML | 244 | -1.32% |
| S5 early warning, momentum | 265 | -0.71% |

Out of 37 crashed run-ups from 1956 to 2024, the early-warning rules were out of the industry in the month the
fall passed 40% in 19 cases (both S4 and S5), the baseline risk rule in 0 and the elastic-net rule in 3.
No trading costs are included, and the dropped months cluster in a few episodes, so these averages are not
independent observations.
