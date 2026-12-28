"""Scoring a default model: ranking, probability quality, and the cost of the decisions it drives."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

# A missed default costs five times as much as reviewing a customer who would have paid anyway.
# The ratio is an assumption. For calibrated probabilities the best threshold is 1 / (1 + ratio).
FN_COST = 5.0
FP_COST = 1.0
THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.01), 2)


def expected_cost(y, p, threshold: float, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> float:
    """Average cost per customer when everyone with p >= threshold is flagged for review."""
    y, flagged = np.asarray(y), np.asarray(p) >= threshold
    missed = (~flagged & (y == 1)).sum()
    needless = (flagged & (y == 0)).sum()
    return float((fn_cost * missed + fp_cost * needless) / len(y))


def best_threshold(y, p, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> float:
    costs = [expected_cost(y, p, t, fn_cost, fp_cost) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(costs))])


def summary(y, p, threshold: float | None = None) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    out = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
    }
    if threshold is not None:
        flagged = p >= threshold
        out.update({
            "threshold": threshold,
            "flagged_share": float(flagged.mean()),
            "recall": float(flagged[y == 1].mean()),
            "precision": float(y[flagged].mean()) if flagged.any() else 0.0,
            "cost_per_customer": expected_cost(y, p, threshold),
        })
    return {k: float(v) for k, v in out.items()}


def balance_recall(y, p, threshold: float, balance) -> float:
    """Like recall, but weighted by outstanding balance: missing a large default counts for more."""
    y, flagged, balance = np.asarray(y), np.asarray(p) >= threshold, np.clip(np.asarray(balance, float), 0, None)
    defaulted = balance[y == 1].sum()
    return float(balance[(y == 1) & flagged].sum() / defaulted) if defaulted else 0.0


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Customers sorted into equal-size groups by predicted risk: predicted vs observed default rate."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    frame["bin"] = pd.qcut(frame["p"], bins, labels=False, duplicates="drop")
    return frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), customers=("y", "size")).reset_index(drop=True)
