# Results

Each file is written by a script in `src/` and overwritten when it runs again.

## run_industry.py

| File | Contents |
|---|---|
| `replication_grid.csv` | Run-up and crash counts under the paper's strict rule. The row with `min_firms=10` and `merge_gap_months=24` is the one compared with the paper. |
| `industry_expanding_window.csv` | Main model comparison; `auc_within_year` is the headline number |
| `firm_filter_comparison.csv` | Same, with and without the 10-firm filter |
| `industry_by_era.csv` | Within-year AUC by era, with the number of comparisons behind each value |
| `industry_lowo_per_wave.csv` | Each crash wave predicted from all the others |
| `industry_episode_level.csv` | One prediction per run-up, made in its first month |
| `industry_hazard.csv` | Crash-start model: will the fall pass 40% next month? |
| `industry_frozen_tests.csv` | Dot-com and 1973 tests: crashes caught and false alarms |
| `frozen_dotcom_scores.csv`, `frozen_analog_1973_scores.csv` | Scores behind those tests |
| `reliability_*.csv` | Predicted probability against observed crash rate, in bins |
| `industry_feature_importance.csv` | Mean absolute SHAP value (gradient boosting) and standardized elastic-net coefficient for each feature |
| `ai_industries_2026-10.csv` | Latest scores for AI-related industries, as percentiles of past run-up months |
| `all_in_domain_industries_2026-10.csv` | Same for every industry currently in a run-up |
| `industry_report.json` | Sample sizes and summary numbers |
| `minfirms_0/` | Everything above without the 10-firm filter |

## run_improve.py and run_clean.py

| File | Contents |
|---|---|
| `improve/dev_results.csv`, `clean/dev_results.csv` | 1955-2002 scores used to pick a version |
| `improve/final_results.json`, `clean/final_results.json` | The one-time 2003-2024 test and the pass/fail check |
| `improve/try_log.csv` | Every version scored in both attempts |

## run_strategy.py

| File | Contents |
|---|---|
| `strategy/strategy_performance.csv` | Return, volatility, Sharpe ratio and drawdown for each portfolio and period |
| `strategy/dropped_months_relative_return.csv` | How the dropped industries did against the portfolio |
| `strategy/crash_episodes_caught.csv` | For each crashed run-up, whether each rule was out in time |
| `strategy/strategy_summary.json` | Bootstrap results and the pass/fail check |

## run_country.py

| File | Contents |
|---|---|
| `country_expanding_window.csv` | Real-time scores for the credit gap and two small models |
| `country_leave_one_wave_out.csv` | Each crisis wave predicted from the others |
| `country_report.json` | Sample sizes and crisis counts |
