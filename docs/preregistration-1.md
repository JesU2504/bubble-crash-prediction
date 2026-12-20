# Pre-registration 1: two candidates to beat the simple model

Written 2026-12-20, 12:05 UTC, before any of the runs below. Background: step 5 of [project-history.md](project-history.md). "Baseline" below means the simple model (logistic regression on the 24-month return).

## Fixed setup
- **Sample:** relaxed run-up months (net 24-month return ≥ 50%), at least 10 firms. Label: drawdown of at least 40% from the current level within 24 months (same as revision 3).
- **Evaluation:** expanding window as in `run_industry.py`: refit yearly, 24-month gap, primary metric within-year AUC.
- **Development period:** test years 1955–2002 only. Every choice is made on this period.
- **Final test:** test years 2003–2024, scored once, after the choices are frozen. This period was already seen in the revision-3 era table, and the write-up will say so.

## Baseline
Logit on the 24-month return (`r24`), unchanged.

## New feature (defined before any run)
`relval`: the industry's log book-to-market minus the average log book-to-market across all industries in the same month. Negative means the industry is expensive relative to its peers. It uses only data available that month.

## Candidate A: ridge regression on the size of the later fall
- **Target:** the maximum drawdown from the current level within 24 months (`1 − fwd_min`), a continuous number. The 40% binary label is used only for scoring.
- **Features:** `r24`, `log_bm`, `issue24`, `relval`, median-imputed and standardized on training data.
- **Converting to a probability:** within each refit, a one-variable logit on the training rows maps the ridge score to a crash probability, used only for the Brier score.
- **Development variants (max 5):** ridge penalty alpha ∈ {0.1, 1, 10, 100, 1000}.

## Candidate B: baseline plus one feature
- **Model:** unpenalized logit on `r24` + `relval`. Justification: a cross-sectional bubble should look expensive relative to peers, not just risen.
- **Development variants (max 5):**
  1. r24 + relval
  2. r24 + relval + r24×relval interaction
  3. r24 + relval, with relval clipped at its training 1st and 99th percentiles

## Selection
For each candidate, the variant with the highest within-year AUC on 1955–2002 goes to the final test. Ties go to the simpler variant (lower index).

## Success rule (all must hold for a candidate to "beat the baseline")
1. Within-year AUC at least **0.03 above** the baseline in **both** 1955–2002 and 2003–2024.
2. Beats the baseline in at least **80%** of year-bootstrap resamples over 1955–2024 (300 resamples).
3. Brier skill vs climatology no worse than the baseline's over 1955–2024.

Otherwise the result is "the baseline wins".

## Count of tries
Before this pre-registration, about 21 non-baseline variants had been scored: 10 in revision 3 and 11 in the idea tests (step 4 of the project history). This adds at most 8 more. Every variant run is logged in `results/improve/try_log.csv`.
