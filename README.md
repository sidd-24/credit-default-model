# Credit Card Default Model

![tests](https://github.com/sidd-24/credit-default-model/actions/workflows/tests.yml/badge.svg)

A model that predicts which credit card customers will miss next month's payment, built and evaluated the way it would be for a real credit risk team. It covers:
- baselines and cross-validation;
- hyperparameter tuning;
- probability calibration;
- a decision threshold set by business cost;
- error analysis by customer group, and SHAP explanations;
- experiment tracking with MLflow;
- a model card.

**→ [Model card](MODEL_CARD.md)**

## Results

30,000 real customers of a Taiwanese bank ([UCI dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)), 22 % of whom defaulted. Test set of 6,000 customers, used once:

| Model | ROC AUC | PR AUC | Defaulters caught | Cost per customer |
|---|---:|---:|---:|---:|
| Review nobody | – | – | 0 % | 1.106 |
| Review everyone | – | – | 100 % | 0.779 |
| Analyst rule (last month's repayment status) | 0.701 | 0.446 | 49.7 % | 0.667 |
| Logistic regression | 0.747 | 0.505 | 67.3 % | 0.609 |
| **LightGBM, tuned** | **0.784** | **0.564** | **76.2 %** | **0.553** |

Cost assumes a missed default costs 5 times as much as reviewing a customer who would have paid. The model's cost is 17 % below the analyst rule and 29 % below reviewing everyone.

![Expected cost by threshold](docs/cost.png)

The predicted probabilities are well calibrated: across ten risk groups, predicted and observed default rates differ by at most 1.9 points.

<p>
<img src="docs/calibration.png" width="38%">
<img src="docs/shap.png" width="58%">
</p>

The strongest signals are the most recent repayment status, the number of months paid late, and how much of the credit limit is used.

**Main weakness.** The model under-predicts risk for customers with the largest credit limits and catches only 60 % of defaulters in that group. Measured by balance rather than by customer, it catches 72 % of defaulted money instead of 76 %. The [model card](MODEL_CARD.md) has the full breakdown by sex, age, education and limit.

## Method

1. **Hold out a test set.** 20 % of customers, stratified by default, untouched until the end.
2. **Baselines first.**
   - An analyst's rule: the historical default rate for each repayment status of last month.
   - Logistic regression on log-scaled amounts.
3. **LightGBM**, first with defaults, then tuned with a 40-trial random search. All models are compared on the same 5 cross-validation folds. The search minimises log loss, because the probabilities are used directly.
4. **Threshold by cost.** The review threshold minimises expected cost on out-of-fold predictions. The test set plays no part in choosing it.
5. **Evaluate once on the test set:**
   - ranking (ROC and PR AUC) and probability quality (Brier score, calibration table);
   - cost and recall at the threshold;
   - balance-weighted recall.
6. **Error analysis** by sex, marital status, age, education and credit limit. Sex and marital status are not model inputs; they are used only for this check.
7. **SHAP** values for what drives the predictions.
8. **MLflow** logs every cross-validation run and the final model with its parameters, metrics and figures.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate             # source .venv/bin/activate on Mac/Linux
pip install -r requirements.txt

python train.py                    # downloads the data, about 2 minutes
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs at http://localhost:5000
pytest                             # 13 tests, no data needed
```

## Project structure

```
data.py          download and clean the UCI data
features.py      model inputs: repayment history, utilisation, payment ratios
metrics.py       expected cost, threshold, calibration, balance recall
train.py         baselines, cross-validation, tuning, test evaluation, error analysis, SHAP, MLflow
MODEL_CARD.md    intended use, results, performance across groups, known weaknesses
results/         metrics.json, cv_results.csv, segments.csv
docs/            charts
tests/           features, metrics and the baseline rule
```

## Limitations

- **Old data.** One bank, one country, 2005. A real model would need re-validation on current data.
- **No out-of-time test.** There's no time order between customers, so no test on a later period was possible.
- **Assumed costs.** The 5:1 cost ratio is an assumption, not a measured figure.
