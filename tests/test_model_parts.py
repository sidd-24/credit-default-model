import numpy as np
import pandas as pd
import pytest

import features
import metrics
from data import clean


def raw_row(**overrides):
    row = {"ID": 1, "LIMIT_BAL": 100_000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 30,
           "default payment next month": 0}
    for i, column in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], start=1):
        row[column] = 0
        row[f"BILL_AMT{i}"] = 10_000
        row[f"PAY_AMT{i}"] = 2_000
    row.update(overrides)
    return row


def frame(*rows):
    return clean(pd.DataFrame(rows))


# ─── Data and features ─────────────────────────────────────────────────────────

def test_clean_renames_months_and_maps_codes():
    df = frame(raw_row(PAY_0=2, EDUCATION=5, MARRIAGE=0, SEX=1))
    assert df.loc[0, "status_1"] == 2 and df.loc[0, "status_2"] == 0
    assert (df.loc[0, "education"], df.loc[0, "marriage"], df.loc[0, "sex"]) == ("other", "other", "male")
    assert "ID" not in df.columns


def test_sex_and_marital_status_are_not_model_inputs():
    X = features.build(frame(raw_row()))
    assert not any(c.startswith(("sex", "marriage")) for c in X.columns)


def test_late_payment_features():
    X = features.build(frame(raw_row(PAY_0=2, PAY_3=1, PAY_5=-1)))
    assert X.loc[0, "months_late"] == 2 and X.loc[0, "max_delay"] == 2


def test_utilization_and_payment_ratio():
    X = features.build(frame(raw_row(BILL_AMT1=50_000, BILL_AMT2=8_000, PAY_AMT1=4_000)))
    assert X.loc[0, "utilization_1"] == 0.5
    assert X.loc[0, "payment_ratio_1"] == 0.5          # paid 4,000 of the previous 8,000 statement


def test_payment_ratio_when_nothing_was_owed():
    paid, bill = pd.Series([0.0, 500.0, 5_000.0]), pd.Series([0.0, -200.0, 1_000.0])
    assert features.payment_ratio(paid, bill).tolist() == [1.0, 1.0, 2.0]   # capped at 2


def test_months_unpaid_counts_bills_left_unpaid():
    X = features.build(frame(raw_row(PAY_AMT1=0, PAY_AMT2=0, BILL_AMT3=0)))
    assert X.loc[0, "months_unpaid"] == 1              # month 2's payment was for an empty statement


def test_signed_log_keeps_sign():
    assert features.signed_log(np.array([-np.e + 1, 0, np.e - 1])).tolist() == pytest.approx([-1, 0, 1])


# ─── Metrics ───────────────────────────────────────────────────────────────────

Y = np.array([1, 1, 0, 0, 0, 0])
P = np.array([0.9, 0.3, 0.4, 0.2, 0.1, 0.05])


def test_expected_cost():
    # threshold 0.35: flags 0.9 and 0.4 -> one missed default (5) and one needless review (1)
    assert metrics.expected_cost(Y, P, 0.35) == pytest.approx(6 / 6)
    assert metrics.expected_cost(Y, P, 0.99) == pytest.approx(10 / 6)        # review nobody


def test_best_threshold_flags_both_defaults():
    t = metrics.best_threshold(Y, P)
    assert 0.2 < t <= 0.3 and metrics.expected_cost(Y, P, t) == pytest.approx(1 / 6)


def test_threshold_follows_the_cost_ratio_for_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert metrics.best_threshold(y, p, fn_cost=5, fp_cost=1) == pytest.approx(1 / 6, abs=0.02)
    assert metrics.best_threshold(y, p, fn_cost=1, fp_cost=1) == pytest.approx(0.5, abs=0.02)


def test_summary_and_balance_recall():
    s = metrics.summary(Y, P, 0.35)
    assert (s["recall"], s["precision"], s["flagged_share"]) == pytest.approx((0.5, 0.5, 2 / 6))
    assert metrics.balance_recall(Y, P, 0.35, [100, 300, 1, 1, 1, 1]) == pytest.approx(0.25)


def test_calibration_table():
    table = metrics.calibration_table(np.r_[np.zeros(50), np.ones(50)], np.r_[np.full(50, 0.1), np.full(50, 0.9)], bins=2)
    assert table["observed"].tolist() == [0.0, 1.0] and table["customers"].tolist() == [50, 50]


# ─── Baseline ──────────────────────────────────────────────────────────────────

def test_analyst_rule_uses_the_default_rate_per_status():
    from train import AnalystRule
    X = pd.DataFrame({"status_1": [-1, -1, 2, 2, 2, 5]})
    rule = AnalystRule().fit(X, [0, 1, 1, 1, 0, 1])
    p = rule.predict_proba(pd.DataFrame({"status_1": [-1, 2, 7]}))[:, 1]
    assert p.tolist() == pytest.approx([0.5, 2 / 3, 1.0])                    # 5 and 7 are capped at 3
