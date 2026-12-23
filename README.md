# Predicting which stock-market bubbles crash

Class project. When an industry's stock prices have risen far more than the market, can a machine-learning
model tell whether a crash will follow?

We use monthly returns for 49 US industries from 1926 to 2026. An industry is in a run-up when its two-year
return beats the market's by at least 50 percentage points (for example, the market is up 20% and the industry up
70% or more). A crash is a fall of 40% or more from that month's price within the next two years. About one
run-up month in six is followed by a crash.

## Results

Bigger run-ups crash more often, and nothing we tried improved on that. Take two industries in a run-up in the
same year, one that later crashed and one that didn't. A logistic regression on the 24-month return alone gives
the higher crash probability to the one that crashed 76% of the time; a coin flip would manage 50%. None of the
roughly 40 machine-learning versions we tried did reliably better. Some did better after 2003 and worse before.
Each run-up month counts as a case, and 1968 alone supplies 43% of the pairs compared, so the 76% leans heavily
on a few busy years. The full table is `results/industry_expanding_window.csv`, column `auc_within_year`.

The models can't tell when a crash will come. Over 90% of the crash months fall in six market-wide sell-offs
(around 1969, 1973, 1981, 2000, 2008 and 2022), which is too few to learn timing from. Signals that might help
with timing, such as volatility and market valuation, point in opposite directions in different decades. The
only timing signal that worked warns one month ahead, after the fall has started.

We also replicate Greenwood, Shleifer and You (2019), "Bubbles for Fama", the paper this project builds on:
41 run-ups and 19 crashes in 1928-2012, against their 40 and 21.

Start with [docs/how-it-works.md](docs/how-it-works.md) for the method, then
[docs/project-history.md](docs/project-history.md) for each step we took and what it showed.

## Running the code

Tested with Python 3.13. The full run takes about five minutes on a laptop.

```
git clone https://github.com/JesU2504/bubble-crash-prediction.git
cd bubble-crash-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd src
python -c "import data; data.download_all()"
python run_industry.py
```

`download_all()` downloads the raw data into `data/raw/`. Some of it can't be stored in the repo;
[data/README.md](data/README.md) explains each dataset and how to get the current Shiller file.

| Command | What it does | Time |
|---|---|---|
| `python run_industry.py` | Main analysis: replication, model comparison, results by era, one-month-ahead crash warning, and tests of models frozen before the dot-com and 1973 crashes | 2.5 min |
| `TUNE=0 python run_industry.py` | Same without the tuned models | 1 min |
| `MIN_FIRMS=0 python run_industry.py` | Same, keeping industries with fewer than 10 firms | 2.5 min |
| `python run_country.py` | Credit-to-GDP gap and banking crises in 43 countries | 20 s |
| `python run_improve.py dev`, then `final` | First attempt to beat the one-variable model under rules written in advance | 30 s |
| `python run_clean.py dev`, then `final` | Second attempt, with cleaned data | 30 s |
| `python run_strategy.py` | Portfolio test that drops the industries the models flag | 10 s |

On Windows, run `set TUNE=0` first instead of putting it before the command.

The `final` steps refuse to run a second time, so the one-off test can't be repeated until it gives a better
answer. To reproduce them, delete `results/improve/final_results.json` or `results/clean/final_results.json`.

Running everything from a fresh clone gives the numbers in `results/`. The only differences are in the fourth
decimal place for the elastic-net models, whose solver isn't seeded, and in the latest-month scores if you use the
older Shiller file.

## Repository layout

| Path | Contents |
|---|---|
| `src/data.py` | Downloads and reads the raw data |
| `src/industry.py` | Industry-month table: crash labels, features, run-up flags |
| `src/evaluate.py` | Models, time-based train/test splits, scoring |
| `src/run_*.py` | One script per analysis |
| `results/` | Output tables; [results/README.md](results/README.md) describes each file |
| `data/` | Dataset guide, BIS credit-gap data, banking-crisis dates, industry summary |
| `docs/` | Method, project history, and the rules written before each pre-registered test |

## License

Code: MIT. Data: see [data/README.md](data/README.md).
