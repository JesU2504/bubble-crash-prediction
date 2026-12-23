# Data used in this project

This page lists every dataset the code reads, where it comes from, and what we take from it. Some files are
included in this repo. Others can't be, because their providers don't allow anyone to republish them. Those are
downloaded straight from the source by one command:

```
cd src
python -c "import data; data.download_all()"
```

That saves the files in `data/raw/`. It takes under a minute.

## Datasets the code reads

| File in `data/raw/` | Source | In this repo? | What we use from it |
|---|---|---|---|
| `49_Industry_Portfolios.csv` | Kenneth R. French Data Library, "49 Industry Portfolios" ([page](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)) | No, downloaded by `download_all()` | Monthly value-weighted returns, number of firms and average firm size for each of the 49 industries (July 1926 to October 2026), plus the yearly book-to-market ratio |
| `F-F_Research_Data_Factors.csv` | Kenneth R. French Data Library, "Fama/French 3 Factors" | No, downloaded by `download_all()` | Monthly market return and the one-month T-bill rate |
| `ie.xls` | Robert Shiller, U.S. stock market data ([shillerdata.com](https://shillerdata.com/)) | No, see below | CAPE ratio, excess CAPE yield, 10-year Treasury yield and CPI, monthly |
| `WS_CREDIT_GAP_csv_flat.csv` | Bank for International Settlements, credit-to-GDP gaps ([page](https://data.bis.org/topics/CREDIT_GAPS)) | Yes | Quarterly credit-to-GDP gap for 43 countries (country analysis only) |
| `../laeven_valencia_2026_tableA1.csv` | Laeven and Valencia (2026), "Systemic Banking Crises Database", IMF Working Paper 2026/094, Table A1 | Yes | Start and end year of each systemic banking crisis (country analysis only). We typed this table in from the paper. |

Sources: Kenneth R. French Data Library; Robert J. Shiller, online data; Bank for International Settlements,
credit-to-GDP gaps (data.bis.org), accessed 20 December 2026; Laeven, L. and Valencia, F. (2026), IMF WP 2026/094.

## Why some files aren't here

The Ken French Data Library says: "We do not allow redistribution of the data in any form, including in software
that is distributed." It does allow academic use, such as producing summary statistics and charts. So the raw
industry files stay out of the repo, and `download_all()` fetches them from the official site instead. Anyone can
get the same files in seconds.

For Shiller's data we couldn't find terms that clearly allow republishing, so we link to it instead.
`download_all()` gets an older copy that ends in September 2024. For data up to the present, download
`ie_data.xls` from shillerdata.com and save it as `data/raw/ie.xls`. The historical results are the same with
either copy; only the latest-month scores change slightly.

The BIS allows its statistics to be reused as long as the BIS is cited as the source, so that file is included.

## Summary of the industry data

`data/summary/industry_summary.csv` gives one row per industry so you can see what the main dataset covers
without downloading anything. It has the first and last month of data, the number of months, the average number
of firms, the average yearly return and volatility, how many months the industry spent in a run-up (with at least
10 firms), and how many of those run-up months were followed by a crash. Run-up months from the last two years
don't have an outcome yet, so they count as run-ups but never as crashes.

Across all 49 industries there are 2,425 run-up months, and 438 of them were followed by a crash.

## Files we looked at but don't use

During the project we also downloaded a few files that the final code doesn't read. They are not included:

- Daily industry returns from the Ken French library, used once in an early check. Not redistributable.
- The Moody's Baa corporate bond spread from FRED (BAA10Y). Moody's doesn't allow it to be republished, and our
  copy only covered 2021 onwards.
- The Jordà-Schularick-Taylor Macrohistory Database ([macrohistory.net](https://www.macrohistory.net/database/)),
  which we considered for the country analysis but didn't end up using.
- The Laeven and Valencia paper itself, which is available from the IMF.
