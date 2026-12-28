# Model card: credit card default risk

## Purpose

The model predicts the probability that a credit card customer misses next month's payment. It is meant to build a **review list**: customers above a risk threshold get attention before the payment is due, such as a reminder, a call or a temporary limit freeze. A person decides what happens to each customer; the model only orders the list.

It is not meant for deciding who gets credit in the first place. It only knows existing customers' repayment behaviour.

## Data

- **Source:** [UCI "Default of Credit Card Clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). 30,000 customers of a Taiwanese bank, with six months of history (April to September 2005) and whether they defaulted in October. 22.1 % defaulted.
- **Split:** 24,000 customers for training and model selection, 6,000 held back as a test set. Both are stratified by default. The test set was used once, after every choice had been made.
- **Inputs:**
  - credit limit and age;
  - monthly repayment status, bill and payment amounts;
  - engineered features: months late, worst delay, credit utilisation, share of each bill paid, months with an unpaid bill;
  - education.
- **Not used as inputs:** sex and marital status. They are kept only to check performance per group, below.
- **Age and education are inputs.** Before real use, the bank would have to check whether that is allowed. In the EU, AI systems that assess the creditworthiness of people are high-risk under the AI Act (Annex III).

## Model

LightGBM (gradient-boosted trees). The parameters came from a 40-trial random search with 5-fold cross-validation, minimising log loss. The search optimises log loss rather than AUC because the probabilities themselves are used to set the threshold.

### Compared on 5-fold cross-validation (training data)

| Model | ROC AUC | PR AUC | Brier |
|---|---:|---:|---:|
| Analyst rule: default rate by last month's repayment status | 0.708 | 0.475 | 0.141 |
| Logistic regression | 0.761 | 0.513 | 0.139 |
| LightGBM, default settings | 0.782 | 0.555 | 0.134 |
| **LightGBM, tuned** | **0.788** | **0.565** | **0.133** |

Most of the gain over logistic regression comes from the tree model itself; tuning adds about 0.006 AUC. The fold-to-fold standard deviation of AUC is 0.004.

## Results on the test set

| | ROC AUC | PR AUC | Brier |
|---|---:|---:|---:|
| **LightGBM, tuned** | **0.784** | **0.564** | **0.134** |
| Logistic regression | 0.747 | 0.505 | 0.142 |
| Analyst rule | 0.701 | 0.446 | 0.143 |

The test result matches cross-validation (0.784 vs 0.788), so model selection did not overfit.

**Calibration.** Across ten risk groups, predicted and observed default rates differ by at most 1.9 points. A predicted 30 % means about 30 %.

## Decision threshold

**Assumption:** missing a default costs five times as much as reviewing a customer who would have paid. The threshold minimises that expected cost on cross-validation predictions, not on the test set.

| At threshold 0.16 | LightGBM | Analyst rule | Review everyone | Review nobody |
|---|---:|---:|---:|---:|
| Customers flagged | 45.8 % | 22.1 % | 100 % | 0 % |
| Defaulters caught | 76.2 % | 49.7 % | 100 % | 0 % |
| Flagged customers who default | 36.8 % | 49.8 % | 22.1 % | – |
| Cost per customer | **0.553** | 0.667 | 0.779 | 1.106 |

The model's cost is 17 % below the analyst rule, 29 % below reviewing everyone and half of reviewing nobody.

For well-calibrated probabilities, the best threshold is 1 / (1 + 5) ≈ 0.17, and the search found 0.16, another sign the probabilities can be trusted. With a cost ratio of r, the best threshold is about 1 / (1 + r). `docs/cost.png` shows the cost at every threshold for the 5:1 ratio.

## Performance across groups (test set)

| Group | Customers | Default rate | Mean predicted | ROC AUC | Defaulters caught |
|---|---:|---:|---:|---:|---:|
| Female | 3,598 | 21.3 % | 21.7 % | 0.788 | 75.2 % |
| Male | 2,402 | 23.4 % | 22.9 % | 0.777 | 77.5 % |
| Age 21–29 | 1,912 | 22.3 % | 23.3 % | 0.786 | 78.2 % |
| Age 30–39 | 2,198 | 20.6 % | 20.5 % | 0.792 | 74.6 % |
| Age 40–49 | 1,341 | 23.3 % | 22.4 % | 0.772 | 74.7 % |
| Age 50+ | 549 | 24.6 % | 24.5 % | 0.774 | 78.5 % |

The model is equally well calibrated for men and women, and catches a similar share of defaulters in each age group. The full breakdown, including education, marital status and credit limit, is in `results/segments.csv`.

## Known weaknesses

- **Large credit lines are under-predicted.** In the highest-limit quarter the model predicts 14.5 % default against 17.0 % observed, and catches only 60 % of defaulters, against 90 % in the lowest quarter. These are the most expensive misses: the model catches 76 % of defaulters but only 72 % of the defaulted balance. A cost function weighted by balance, or a separate threshold for large limits, would address this.
- **High-school customers** are ranked less well (AUC 0.738 vs 0.796 for graduate school).
- **Very small groups** (education "other", 82 customers; marital status "other", 75) have too few cases to judge.
- **Many customers flagged.** At a 5:1 cost ratio the model flags 46 % of customers. This only makes sense if the review is cheap, like an automated reminder. If a review means a phone call, the cost ratio and threshold must be set again.

## Limits of the data

- One bank, one country, 2005. Repayment behaviour and the meaning of features like utilisation change with the economy, so the model would need re-validation on current data before any real use.
- The data covers six months and has no time order between customers, so no out-of-time test was possible. A real deployment would test on a later period.
- The cost ratio is an assumption, not a measured figure.

## Reproduce

```bash
python train.py        # about 2 minutes; writes results/, docs/ and an MLflow run
```
