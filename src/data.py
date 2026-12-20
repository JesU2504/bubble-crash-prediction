"""Download and parse the public data sources used by the project.

Sources (all free):
  Ken French Data Library : 49 industry portfolios (returns, firm counts, firm size, BE/ME)
                            and Fama-French factors (market return, T-bill)
  Shiller online data     : CAPE, excess CAPE yield, GS10, CPI (monthly, 1871-)
  BIS                     : credit-to-GDP gaps (quarterly, 44 economies)
"""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
KF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
URLS = {
    "49_Industry_Portfolios.csv": KF + "49_Industry_Portfolios_CSV.zip",
    "F-F_Research_Data_Factors.csv": KF + "F-F_Research_Data_Factors_CSV.zip",
    "WS_CREDIT_GAP_csv_flat.csv": "https://data.bis.org/static/bulk/WS_CREDIT_GAP_csv_flat.zip",
    # This Shiller link is an old mirror whose file ends in September 2024. For data up to today,
    # download ie_data.xls by hand from https://shillerdata.com and save it as data/raw/ie.xls.
    "ie.xls": "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
}


def download_all(force: bool = False) -> None:
    os.makedirs(RAW, exist_ok=True)
    for name, url in URLS.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path) and not force:
            continue
        blob = urllib.request.urlopen(url, timeout=120).read()
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                blob = z.read(z.namelist()[0])
        with open(path, "wb") as f:
            f.write(blob)


# ---------------------------------------------------------------- Ken French
def _kf_sections(path: str) -> dict[str, pd.DataFrame]:
    """Split a Ken French CSV into its titled sections, keeping monthly (YYYYMM) rows."""
    lines = open(path, encoding="latin-1").read().splitlines()
    sections, title, header, rows = {}, None, None, []

    def flush():
        if title and header and rows:
            df = pd.DataFrame(rows, columns=["date"] + header)
            sections[title] = df

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(","):  # header row
            header = [c.strip() for c in s.split(",")[1:]]
            continue
        first = s.split(",")[0].strip()
        if first.isdigit():
            if len(first) == 6:  # monthly rows only
                rows.append([first] + [float(v) for v in s.split(",")[1:]])
            continue
        flush()
        title, header, rows = s, None, []
    flush()
    out = {}
    for k, df in sections.items():
        df["date"] = pd.PeriodIndex(pd.to_datetime(df["date"], format="%Y%m"), freq="M")
        df = df.set_index("date").replace([-99.99, -999.0], np.nan)
        out[k] = df
    return out


def load_industries() -> dict[str, pd.DataFrame]:
    """Monthly panels (index=month, columns=49 industries)."""
    sec = _kf_sections(os.path.join(RAW, "49_Industry_Portfolios.csv"))
    return {
        "ret": sec["Average Value Weighted Returns -- Monthly"] / 100.0,
        "nfirms": sec["Number of Firms in Portfolios"],
        "size": sec["Average Firm Size"],
    }


def load_bm() -> pd.DataFrame:
    """Annual 'Sum of BE / Sum of ME' (one value per year, rows are YYYY)."""
    lines = open(os.path.join(RAW, "49_Industry_Portfolios.csv"), encoding="latin-1").read().splitlines()
    i = next(n for n, l in enumerate(lines) if l.strip() == "Sum of BE / Sum of ME")
    header = [c.strip() for c in lines[i + 1].split(",")[1:]]
    rows = []
    for l in lines[i + 2:]:
        parts = l.split(",")
        if not parts[0].strip().isdigit():
            break
        rows.append([int(parts[0])] + [float(v) for v in parts[1:]])
    df = pd.DataFrame(rows, columns=["year"] + header).set_index("year")
    return df.replace([-99.99, -999.0], np.nan)


def load_market() -> pd.DataFrame:
    sec = _kf_sections(os.path.join(RAW, "F-F_Research_Data_Factors.csv"))
    f = list(sec.values())[0] / 100.0
    return pd.DataFrame({"mkt": f["Mkt-RF"] + f["RF"], "rf": f["RF"]})


# ---------------------------------------------------------------- Shiller
def load_shiller() -> pd.DataFrame:
    x = pd.read_excel(os.path.join(RAW, "ie.xls"), sheet_name="Data", header=None, skiprows=8)
    x = x[[0, 4, 6, 12, 16]]
    x.columns = ["date", "cpi", "gs10", "cape", "ecy"]
    x = x[pd.to_numeric(x["date"], errors="coerce").notna()].copy()
    d = x["date"].astype(float)
    yr = d.astype(int)
    mo = np.round((d - yr) * 100).astype(int)
    x.index = pd.PeriodIndex([pd.Period(year=a, month=b, freq="M") for a, b in zip(yr, mo)])
    return x.drop(columns="date").apply(pd.to_numeric, errors="coerce")


# ---------------------------------------------------------------- BIS
def load_credit_gap() -> pd.DataFrame:
    """Quarterly BIS credit-to-GDP gap (actual minus HP trend, % of GDP). index=quarter, columns=ISO2."""
    df = pd.read_csv(os.path.join(RAW, "WS_CREDIT_GAP_csv_flat.csv"))
    dtype = df["CG_DTYPE:Credit gap data type"]
    df = df[dtype.str.startswith("C:")]  # C: credit-to-GDP gaps (actual-trend)
    df = df.assign(
        cty=df["BORROWERS_CTY:Borrowers' country"].str.split(":").str[0],
        q=pd.PeriodIndex(df["TIME_PERIOD:Time period or range"].str.replace("-", ""), freq="Q"),
    )
    return df.pivot_table(index="q", columns="cty", values="OBS_VALUE:Observation Value")
