# Predicting which stock-market bubbles crash

This is a class project. It asks a simple question: when an industry's stock prices have shot up, can a
machine-learning model tell whether they will crash afterwards?

We use 100 years of monthly returns for 49 US industries (1926 to 2026). An industry is in a "run-up" when it has
beaten the overall market by at least 50% over the past two years. It "crashes" when its price falls by 40% or
more at some point in the next two years. About one run-up month in six is followed by a crash.

## What we found

The best predictor is the size of the run-up itself. A one-variable model that only looks at an industry's return
over the last 24 months ranks crash risk well: if you pick one run-up that later crashed and one from the same year that didn't, it
gives the crashing one a higher score about 76% of the time. A coin flip would manage 50%.

None of the machine-learning models we tried did reliably better. We tried about 40 versions, including elastic-net
logistic regression, gradient-boosted trees, tuned and calibrated variants, a ridge model that predicts the size
of the fall, and a copy of a published industry approach ("Measuring Market Froth"). Some of them won in one period
(usually after 2003) and lost in another.

The reasons, as far as we could tell:

- There are very few independent crash episodes. Most crashes happen together in a handful of market-wide
  sell-offs (for example 1970, 1973-74, 1981-82, 2000-02 and 2008), so the data holds maybe 7 to 10 real "events".
- Most other warning signs (valuations, volatility, new share issues) help in one era and point the wrong way in
  another. Only the size of the run-up worked in every era.
- With so little data, a flexible model mostly learns the quirks of the period it was trained on.

Two things did work in a limited way. During a run-up, a gradient-boosting model is better than a simple momentum
model at warning, one month ahead, that the industry's fall is about to pass 40%. And in a test portfolio, the industries flagged by the
simple model or by the early-warning model went on to do worse than average, although the effect on a whole
portfolio of 49 industries is very small.

We also replicated the paper this project builds on (Greenwood, Shleifer and You, "Bubbles for Fama", 2019):
we count 41 run-ups and 19 crashes for 1928 to 2012, against their 40 and 21.

The full story, in the order we did things, is in [docs/project-history.md](docs/project-history.md). The method
is explained step by step in [docs/how-it-works.md](docs/how-it-works.md).

## Running it

Tested with Python 3.13. Everything runs on a laptop in about five minutes.

```
git clone <this repo>
cd <repo folder>
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd src
python -c "import data; data.download_all()"
python run_industry.py
```

`download_all()` fetches the Ken French industry data, the Fama-French market factors and an older copy of
Robert Shiller's market data, and saves them in `data/raw/`. The BIS credit-gap file is already included. The
Ken French files can't be included because the library doesn't allow redistribution.
[data/README.md](data/README.md) lists every dataset, where it comes from and what we use from it, and
`data/summary/industry_summary.csv` summarises the industry data.

For Shiller data up to the present, download `ie_data.xls` from [shillerdata.com](https://shillerdata.com/)
and save it as `data/raw/ie.xls` before running anything. Without it, the market-valuation features stop in
September 2024. The main results don't depend on them.

The scripts, in the order they were written:

| Command | What it does | Time |
|---|---|---|
| `python run_industry.py` | Main analysis: replication, model comparison, results by era, crash-start model, dot-com and 1973 tests, current scores | about 2.5 min |
| `TUNE=0 python run_industry.py` | Same, without the slow tuned models | about 1 min |
| `MIN_FIRMS=0 python run_industry.py` | Same, also keeping industries with fewer than 10 firms (writes to `results/minfirms_0/`) | about 3 min |
| `python run_country.py` | Side analysis: do credit booms warn of banking crises across 43 countries? | under 1 min |
| `python run_improve.py dev` then `python run_improve.py final` | First pre-registered attempt to beat the simple model | under 1 min |
| `python run_clean.py dev` then `python run_clean.py final` | Second attempt, with cleaned data | under 1 min |
| `python run_strategy.py` | Investing-rule test: what if you had avoided the flagged industries? | under 1 min |

The two `final` steps run only once. They refuse to run if `results/improve/final_results.json` or
`results/clean/final_results.json` already exists. This stops anyone (us included) from re-running the final
test until it looks good. Delete those files if you want to reproduce the numbers from scratch.

We checked this by cloning the repo into an empty folder and running every script. The numbers came out the same
as the ones in `results/`, with two small exceptions. The elastic-net solver isn't seeded, so elastic-net results
can differ from the fourth decimal place onwards. And if you use the older Shiller file from `download_all()`, the
latest-month scores in `ai_industries_2026-10.csv` move by a few percentile points. Everything else, including
all the historical results, is identical.

Running the pre-registered scripts again adds new rows to `results/improve/try_log.csv` and updates the time
stamps in the `frozen_pick*.json` files.

On Windows, set environment variables like this instead: `set TUNE=0` and then `python run_industry.py`.

## What's in the repo

| Path | Contents |
|---|---|
| `src/data.py` | Downloads and reads the raw data |
| `src/industry.py` | Builds the table of industry-months: crash labels, warning signs, run-up flags |
| `src/evaluate.py` | The models, the train/test splitting over time, and the scoring |
| `src/run_*.py` | One script per analysis (see the table above) |
| `results/` | Every output table, as CSV or JSON. [results/README.md](results/README.md) says which file is which |
| `data/` | Dataset guide (`data/README.md`), the BIS credit-gap file, the banking-crisis dates and a summary of the industry data |
| `docs/` | How the method works, the project history, and the rules we wrote down before each test |

## Data sources

- Kenneth R. French Data Library: 49 industry portfolios and the Fama-French factors.
- Robert Shiller: US stock market valuation data (CAPE).
- Bank for International Settlements: credit-to-GDP gaps.
- Laeven, L. and Valencia, F. (2026), systemic banking crises database, IMF Working Paper 2026/094.

## License

The code is under the MIT license. The data belongs to the providers listed above.
