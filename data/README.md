# Data

| File | Source | In the repo | Used for |
|---|---|---|---|
| `raw/49_Industry_Portfolios.csv` | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 49 Industry Portfolios | No | Monthly returns, number of firms, average firm size and yearly book-to-market for 49 industries, July 1926 to October 2026 |
| `raw/F-F_Research_Data_Factors.csv` | Kenneth R. French Data Library, Fama/French 3 Factors | No | Market return and T-bill rate |
| `raw/ie.xls` | [Robert Shiller](https://shillerdata.com/), U.S. stock market data | No | CAPE, excess CAPE yield, 10-year Treasury yield, CPI |
| `raw/WS_CREDIT_GAP_csv_flat.csv` | [Bank for International Settlements](https://data.bis.org/topics/CREDIT_GAPS), credit-to-GDP gaps, accessed 20 December 2026 | Yes | Credit gap for 43 countries, quarterly (country analysis) |
| `laeven_valencia_2026_tableA1.csv` | Laeven and Valencia (2026), Systemic Banking Crises Database, IMF Working Paper 2026/094, Table A1 | Yes | Banking-crisis start and end years (country analysis), typed in from the paper |
| `summary/industry_summary.csv` | Computed from the Ken French data | Yes | One row per industry: dates covered, average number of firms, average return and volatility, run-up months, and run-up months followed by a crash |

The files marked "No" are downloaded by:

```
cd src
python -c "import data; data.download_all()"
```

The Ken French library does not allow its data to be redistributed, but it allows summary statistics, which is
what `summary/industry_summary.csv` contains. We found no terms that clearly allow republishing Shiller's file.
`download_all()` fetches an older copy that ends in September 2024; for current data, save `ie_data.xls` from
shillerdata.com as `raw/ie.xls`. Historical results are the same with either copy. The BIS allows reuse with the
BIS cited as the source.

In the summary, run-up months from the last two years have no outcome yet, so they never count as crashes.
Across the 49 industries there are 2,425 run-up months, 438 of them followed by a crash.

Not used by the final code, and not included: daily industry returns (Ken French), the Moody's Baa spread from
FRED, the Jordà-Schularick-Taylor Macrohistory Database, and the Laeven and Valencia paper itself.
