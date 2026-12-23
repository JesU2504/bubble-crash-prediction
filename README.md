# Predicting which stock-market bubbles crash

Class project. When an industry's stock prices have risen far more than the market, can a machine-learning
model tell whether a crash will follow?

We use monthly returns for 49 US industries from 1926 to 2026. An industry is in a run-up when it has beaten the
market by at least 50 percentage points over two years. A crash is a fall of 40% or more within the following two
years. About one run-up month in six is followed by a crash.

## Results

A logistic regression on a single variable, the industry's 24-month return, ranks crash risk correctly about
76% of the time when comparing two run-ups from the same year (50% would be chance). None of the roughly 40
machine-learning versions we tried beat it reliably. Some did better after 2003 and worse before.

We can tell which booms are riskier, but not when they will burst. Most crashes happen during market-wide
sell-offs, the data holds only 7 to 10 of those, and most other warning signs change direction from one era to
the next. The models only warn reliably about a month ahead, once the fall has started.

We also replicate Greenwood, Shleifer and You (2019), "Bubbles for Fama": 41 run-ups and 19 crashes in 1928-2012,
against their 40 and 21.

[docs/how-it-works.md](docs/how-it-works.md) explains the method. [docs/project-history.md](docs/project-history.md)
goes through everything we tried and what each step showed.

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
| `python run_industry.py` | Main analysis: replication, model comparison, results by era, crash-start model, dot-com and 1973 tests | 2.5 min |
| `TUNE=0 python run_industry.py` | Same without the tuned models | 1 min |
| `MIN_FIRMS=0 python run_industry.py` | Same, keeping industries with fewer than 10 firms | 2.5 min |
| `python run_country.py` | Credit-to-GDP gap and banking crises in 43 countries | 20 s |
| `python run_improve.py dev`, then `final` | First pre-registered attempt to beat the one-variable model | 30 s |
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
