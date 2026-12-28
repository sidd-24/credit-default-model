"""
Trains and evaluates the default model.

1. Hold back 20 % of customers as a test set; it is used once, at the end.
2. Compare an analyst's rule, logistic regression and LightGBM with 5-fold cross-validation.
3. Tune LightGBM with a random search, on the same folds.
4. Pick the review threshold from out-of-fold predictions, by expected cost.
5. Fit on all training data, evaluate on the test set, break the errors down by segment,
   explain the model with SHAP, and log everything to MLflow.

    python train.py [--quick]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import features
import metrics
from data import TARGET, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
FOLDS = StratifiedKFold(5, shuffle=True, random_state=SEED)


class AnalystRule(BaseEstimator, ClassifierMixin):
    """What a credit analyst would do without a model: look at last month's repayment status."""

    def fit(self, X, y):
        status = X["status_1"].clip(-2, 3)
        self.rates_ = pd.Series(np.asarray(y)).groupby(status.to_numpy()).mean()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = X["status_1"].clip(-2, 3).map(self.rates_).fillna(self.rates_.mean()).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def logistic_regression() -> Pipeline:
    money = ColumnTransformer([("money", FunctionTransformer(features.signed_log), features.MONEY)], remainder="passthrough")
    return Pipeline([("money", money), ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=3000))])


def lightgbm(**params) -> LGBMClassifier:
    return LGBMClassifier(random_state=SEED, verbose=-1, **params)


SEARCH_SPACE = {
    "n_estimators": randint(150, 900),
    "learning_rate": loguniform(0.01, 0.1),
    "num_leaves": randint(8, 64),
    "min_child_samples": randint(20, 300),
    "subsample": uniform(0.6, 0.4),
    "subsample_freq": [1],
    "colsample_bytree": uniform(0.4, 0.6),
    "reg_lambda": loguniform(0.01, 30),
}


def out_of_fold(model, X, y) -> tuple[np.ndarray, list[float]]:
    p = cross_val_predict(model, X, y, cv=FOLDS, method="predict_proba")[:, 1]
    fold_auc = [roc_auc_score(y.iloc[test], p[test]) for _, test in FOLDS.split(X, y)]
    return p, fold_auc


def segments(test: pd.DataFrame, p: np.ndarray, threshold: float) -> pd.DataFrame:
    frame = test.assign(p=p, flagged=p >= threshold)
    frame["age band"] = pd.cut(frame["age"], [0, 29, 39, 49, 120], labels=["21-29", "30-39", "40-49", "50+"]).astype(str)
    frame["limit band"] = pd.qcut(frame["limit"], 4, labels=["lowest 25 %", "second", "third", "highest 25 %"]).astype(str)
    rows = []
    for column in ["sex", "marriage", "age band", "education", "limit band"]:
        for value, part in frame.groupby(column):
            defaults = part[part[TARGET] == 1]
            rows.append({
                "segment": column, "value": value, "customers": len(part), "default_rate": part[TARGET].mean(),
                "mean_predicted": part["p"].mean(),
                "roc_auc": roc_auc_score(part[TARGET], part["p"]) if part[TARGET].nunique() == 2 else None,
                "flagged_share": part["flagged"].mean(), "recall": defaults["flagged"].mean() if len(defaults) else None,
            })
    return pd.DataFrame(rows)


def plot_cost(y, p_model, p_rule, threshold, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    flag_none = metrics.FN_COST * np.mean(y)
    for p, label, color in [(p_model, "LightGBM (tuned)", "#2563eb"), (p_rule, "Analyst rule", "#9ca3af")]:
        ax.plot(metrics.THRESHOLDS, [metrics.expected_cost(y, p, t) for t in metrics.THRESHOLDS], label=label, color=color)
    ax.axhline(flag_none, color="#b91c1c", linestyle=":", label="Review nobody")
    ax.axvline(threshold, color="#2563eb", linestyle="--", linewidth=1)
    ax.set_xlabel("Review everyone with predicted default risk above")
    ax.set_ylabel("Cost per customer")
    ax.set_title("Expected cost, missed default = 5 × needless review", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(table: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color="#9ca3af", linewidth=1)
    ax.plot(table["predicted"], table["observed"], "o-", color="#2563eb")
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on the test set (10 risk groups)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shap(model, X, path):
    sample = X.sample(2000, random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    values = values[1] if isinstance(values, list) else values
    shap.summary_plot(values, sample, max_display=12, show=False, plot_size=(7, 5))
    plt.title("What drives the predicted risk (SHAP, test set)", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(quick: bool = False):
    df = load()
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    X_train, y_train = features.build(train), train[TARGET]
    X_test, y_test = features.build(test), test[TARGET]

    Path("results").mkdir(exist_ok=True)
    Path("docs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("credit-default")

    # 1-2. Baselines and models on cross-validation
    candidates = {"analyst rule": AnalystRule(), "logistic regression": logistic_regression(), "lightgbm (default)": lightgbm()}
    search = RandomizedSearchCV(lightgbm(), SEARCH_SPACE, n_iter=5 if quick else 40, scoring="neg_log_loss",
                                cv=FOLDS, random_state=SEED, n_jobs=-1)
    search.fit(X_train, y_train)
    candidates["lightgbm (tuned)"] = lightgbm(**search.best_params_)

    oof, cv_rows = {}, []
    for name, model in candidates.items():
        p, fold_auc = out_of_fold(model, X_train, y_train)
        oof[name] = p
        row = {"model": name, **metrics.summary(y_train, p), "roc_auc_fold_sd": float(np.std(fold_auc))}
        cv_rows.append(row)
        with mlflow.start_run(run_name=f"cv: {name}"):
            mlflow.log_params(model.get_params() if name.startswith("lightgbm") else {"model": name})
            mlflow.log_metrics({f"cv_{k}": v for k, v in row.items() if k != "model"})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv("results/cv_results.csv", index=False)
    print(cv.round(4).to_string(index=False))

    # 3. Threshold from out-of-fold predictions, never from the test set
    chosen = "lightgbm (tuned)"
    threshold = metrics.best_threshold(y_train, oof[chosen])
    rule_threshold = metrics.best_threshold(y_train, oof["analyst rule"])

    # 4. Final fit and the one look at the test set
    model = clone(candidates[chosen]).fit(X_train, y_train)
    rule = AnalystRule().fit(X_train, y_train)
    lr = logistic_regression().fit(X_train, y_train)
    p_test = model.predict_proba(X_test)[:, 1]
    p_rule = rule.predict_proba(X_test)[:, 1]
    test_results = {
        "lightgbm (tuned)": metrics.summary(y_test, p_test, threshold),
        "logistic regression": metrics.summary(y_test, lr.predict_proba(X_test)[:, 1], metrics.best_threshold(y_train, oof["logistic regression"])),
        "analyst rule": metrics.summary(y_test, p_rule, rule_threshold),
        "review nobody": {"cost_per_customer": float(metrics.FN_COST * y_test.mean())},
        "review everyone": {"cost_per_customer": float(metrics.FP_COST * (1 - y_test.mean()))},
    }
    # share of the defaulted balance (last statement) that the review list would have caught
    test_results[chosen]["balance_recall"] = metrics.balance_recall(y_test, p_test, threshold, test["bill_1"])
    seg = segments(test, p_test, threshold)
    seg.to_csv("results/segments.csv", index=False)
    calibration = metrics.calibration_table(y_test, p_test)

    plot_cost(y_test.to_numpy(), p_test, p_rule, threshold, "docs/cost.png")
    plot_calibration(calibration, "docs/calibration.png")
    plot_shap(model, X_test, "docs/shap.png")

    results = {"train_customers": len(train), "test_customers": len(test), "default_rate": float(df[TARGET].mean()),
               "best_params": {k: (float(v) if isinstance(v, float) else v) for k, v in search.best_params_.items()},
               "threshold": threshold, "cost": {"missed_default": metrics.FN_COST, "needless_review": metrics.FP_COST},
               "test": test_results, "calibration": calibration.to_dict("records")}
    Path("results/metrics.json").write_text(json.dumps(results, indent=2, default=float))

    with mlflow.start_run(run_name="final: lightgbm (tuned)"):
        mlflow.log_params({**search.best_params_, "threshold": threshold})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_results[chosen].items()})
        mlflow.log_artifacts("docs", "figures")
        mlflow.log_artifact("results/segments.csv")
        mlflow.lightgbm.log_model(model.booster_, name="model", input_example=X_test.head(3).astype(float))

    print(json.dumps(test_results, indent=2))
    print(seg.round(3).to_string(index=False))
    print(calibration.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="5 search iterations instead of 40")
    main(parser.parse_args().quick)
