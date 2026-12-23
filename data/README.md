# Data

The project reads five data files. Two are in this repo: the BIS credit gap (`raw/WS_CREDIT_GAP_csv_flat.csv`)
and the banking-crisis dates (`laeven_valencia_2026_tableA1.csv`). The other three can't be republished, so this
command downloads them into `raw/`:

```
cd src
python -c "import data; data.download_all()"
```

| Dataset | Source | In the repo? |
|---|---|---|
| Monthly returns, firm counts and book-to-market for 49 US industries, 1926-2026 (`raw/49_Industry_Portfolios.csv`) | [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | No. The library forbids redistribution. `download_all()` gets it. |
| Market return and T-bill rate (`raw/F-F_Research_Data_Factors.csv`) | Ken French Data Library | No, same reason. `download_all()` gets it. |
| Market valuation: CAPE, interest rates, CPI (`raw/ie.xls`) | [Robert Shiller](https://shillerdata.com/) | No, no clear permission to republish. `download_all()` gets an older online copy that ends in September 2024; the current file is on Shiller's site. |
| Credit-to-GDP gap, 43 countries (`raw/WS_CREDIT_GAP_csv_flat.csv`) | [BIS](https://data.bis.org/topics/CREDIT_GAPS) | Yes |
| Banking-crisis dates (`laeven_valencia_2026_tableA1.csv`) | Laeven and Valencia (2026), IMF Working Paper 2026/094 | Yes, typed in from the paper |

`summary/industry_summary.csv` gives an overview of the industry data without downloading it. It has one row per
industry with the years covered, number of firms, average return, volatility, run-up months and crashes.
