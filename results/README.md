# Results files

Every file here is produced by a script in `src/`. Rerunning the script overwrites it.

## Main analysis (`run_industry.py`)

| File | What it shows |
|---|---|
| `replication_grid.csv` | Run-up and crash counts under the paper's strict rule, for different firm-count filters and merge gaps. The row with `min_firms=10` and `merge_gap_months=24` is the one compared with the paper. |
| `industry_expanding_window.csv` | The main model comparison. One row per model; `auc_within_year` is the headline number. |
| `firm_filter_comparison.csv` | The same comparison with and without the 10-firm filter. |
| `industry_by_era.csv` | Within-year AUC split by era (1955-79, 1980-95, 1996-2002, 2003-24), with the number of comparisons each rests on. |
| `industry_lowo_per_wave.csv` | A different test: leave out one crash wave at a time and predict it from all the others. |
| `industry_episode_level.csv` | One prediction per run-up, made in its first month, instead of one per month. |
| `industry_hazard.csv` | The crash-start model: will the fall pass 40% next month? |
| `industry_frozen_tests.csv` | Dot-com and 1973 tests with frozen models: crashes caught and false alarms. |
| `frozen_dotcom_scores.csv`, `frozen_analog_1973_scores.csv` | The scores behind those tests, one row per industry-month. |
| `reliability_*.csv` | Predicted probability against actual crash rate, in bins (are the probabilities honest?). |
| `industry_feature_importance.csv` | How much each feature mattered: average SHAP value for gradient boosting, and the elastic net's standardized coefficients. |
| `ai_industries_2026-10.csv` | Latest scores for the AI-related industries, as percentiles of past run-up months. |
| `all_in_domain_industries_2026-10.csv` | The same for every industry currently in a run-up. |
| `industry_report.json` | Sample sizes and other summary numbers from the run. |
| `minfirms_0/` | The whole analysis again without the 10-firm filter (`MIN_FIRMS=0 python run_industry.py`). |

## Pre-registered attempts

| File | What it shows |
|---|---|
| `improve/` | First attempt (`run_improve.py`): `dev_results.csv` has the 1955-2002 scores used to pick a version, `final_results.json` the one-time test. |
| `improve/try_log.csv` | Every model version scored in both attempts, with time stamps. |
| `clean/` | Second attempt with cleaned data (`run_clean.py`), same layout. |

## Investing-rule test (`run_strategy.py`)

| File | What it shows |
|---|---|
| `strategy/strategy_performance.csv` | Return, volatility, Sharpe ratio and worst loss for each portfolio and period. |
| `strategy/dropped_months_relative_return.csv` | How the industries each rule dropped did compared with the portfolio. |
| `strategy/crash_episodes_caught.csv` | For each crashed run-up, whether each rule was out of it in time. |
| `strategy/strategy_summary.json` | Bootstrap results and the pass/fail check from the rules. |

## Country check (`run_country.py`)

| File | What it shows |
|---|---|
| `country_expanding_window.csv` | Real-time scores for the credit gap and two small models, for two different start dates. |
| `country_leave_one_wave_out.csv` | Leave out one crisis wave at a time. |
| `country_report.json` | Sample sizes and crisis counts. |
