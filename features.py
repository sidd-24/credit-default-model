"""
Model inputs. Sex and marital status are deliberately not used: they are only kept to
check afterwards that the model works equally well for each group.
"""
import numpy as np
import pandas as pd

MONTHS = range(1, 7)
MONEY = ["limit", *(f"bill_{m}" for m in MONTHS), *(f"paid_{m}" for m in MONTHS)]
EDUCATION_LEVELS = ["graduate school", "university", "high school", "other"]


def payment_ratio(paid: pd.Series, bill: pd.Series) -> pd.Series:
    """Share of last month's statement that was paid. Nothing owed counts as fully paid."""
    ratio = paid / bill.where(bill > 0)
    return ratio.fillna(1.0).clip(0, 2)


def build(df: pd.DataFrame) -> pd.DataFrame:
    status = df[[f"status_{m}" for m in MONTHS]]
    bills = df[[f"bill_{m}" for m in MONTHS]]
    # a payment in month m settles the statement of month m + 1 (the month before)
    ratios = pd.concat([payment_ratio(df[f"paid_{m}"], df[f"bill_{m + 1}"]) for m in range(1, 6)], axis=1)
    unpaid = pd.concat([(df[f"paid_{m}"] == 0) & (df[f"bill_{m + 1}"] > 0) for m in range(1, 6)], axis=1)

    out = df[["limit", "age", *status.columns, *bills.columns, *(f"paid_{m}" for m in MONTHS)]].copy()
    out["months_late"] = (status > 0).sum(axis=1)
    out["max_delay"] = status.max(axis=1).clip(lower=0)
    out["utilization_1"] = df["bill_1"] / df["limit"]
    out["avg_utilization"] = bills.mean(axis=1) / df["limit"]
    out["bill_trend"] = (df["bill_1"] - df["bill_6"]) / df["limit"]
    out["payment_ratio_1"] = ratios.iloc[:, 0]
    out["avg_payment_ratio"] = ratios.mean(axis=1)
    out["months_unpaid"] = unpaid.sum(axis=1)
    for level in EDUCATION_LEVELS:
        out[f"education_{level.replace(' ', '_')}"] = (df["education"] == level).astype(int)
    return out


def signed_log(x):
    """log1p that keeps the sign: bills can be negative (customer overpaid)."""
    return np.sign(x) * np.log1p(np.abs(x))
