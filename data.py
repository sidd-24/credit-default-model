"""
Loads the UCI "Default of Credit Card Clients" data: 30,000 credit card customers of a
Taiwanese bank (2005), with six months of repayment history and whether they defaulted
on the next payment.

Columns are renamed so that month 1 is the most recent one (September 2005) and month 6
the oldest (April 2005).
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW = Path("data/credit.xls")
TARGET = "default"

STATUS_MONTHS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]     # the source skips PAY_1
EDUCATION = {1: "graduate school", 2: "university", 3: "high school"}      # 0, 4, 5, 6 -> other/unknown
MARRIAGE = {1: "married", 2: "single"}                                    # 0, 3 -> other


def download() -> None:
    RAW.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    name = next(n for n in archive.namelist() if n.endswith(".xls"))
    RAW.write_bytes(archive.read(name))


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    renames = {"LIMIT_BAL": "limit", "AGE": "age", "default payment next month": TARGET}
    for i, column in enumerate(STATUS_MONTHS, start=1):
        renames[column] = f"status_{i}"
        renames[f"BILL_AMT{i}"] = f"bill_{i}"
        renames[f"PAY_AMT{i}"] = f"paid_{i}"
    df = raw.rename(columns=renames)
    df["education"] = df["EDUCATION"].map(EDUCATION).fillna("other")
    df["marriage"] = df["MARRIAGE"].map(MARRIAGE).fillna("other")
    df["sex"] = df["SEX"].map({1: "male", 2: "female"})
    # status: -2 no consumption, -1 paid in full, 0 revolving credit, 1..8 months late
    return df.drop(columns=["ID", "SEX", "EDUCATION", "MARRIAGE"])


def load() -> pd.DataFrame:
    if not RAW.exists():
        download()
    return clean(pd.read_excel(RAW, header=1, engine="calamine"))
