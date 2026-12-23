# ChurnLens Model Card

**Model:** ChurnLens MLP v1.0.0  
**Task:** Binary customer-churn scoring with local and global explanations  
**Framework:** PyTorch 2.16.0+cpu · scikit-learn 1.10.0 · Python 3.12  
**Last trained:** 2026-12-23 (UTC)  
**Code:** this repository (`churnlens/training.py`, `churnlens/model.py`, `churnlens/preprocessing.py`)

---

## 1. Intended use

ChurnLens is a **portfolio and decision-support project**. It estimates the probability that a telecom
customer will churn, assigns a risk tier, explains which factors moved the score relative to a stable
reference profile, and maps the top drivers to a rule-based retention playbook.

**Suitable for**

- Practising and demonstrating end-to-end ML engineering: data cleaning, feature engineering, PyTorch
  training, evaluation, explainability, API design, batch scoring, tests and containerisation.
- Exploring how contract, tenure, billing and add-on signals relate to churn in the IBM Telco dataset.
- Prioritising hypothetical retention outreach in a demo or classroom setting.

**Not suitable for**

- Production retention decisions without validation on the organisation's own data, calibration checks,
  fairness review, drift monitoring and human oversight.
- Credit, pricing, employment, insurance or any other high-stakes eligibility decision.
- Causal claims. A driver that increases the score is associated with churn in this dataset; changing it
  will not necessarily change churn in the real world.
- Customers outside the data distribution (other industries, regions, time periods or plan structures).

---

## 2. Data

| Item | Value |
| --- | --- |
| Dataset | [IBM Telco Customer Churn](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (public sample) |
| Raw rows | 7,043 customers |
| Rows used | 7,043 |
| Target | `Churn` = Yes → 1, No → 0 |
| Churn rate | 26.54% (1,869 churners) |
| Raw predictors | 17 behavioural, service and billing fields |
| Excluded fields | `customerID` (identifier), `gender` and `SeniorCitizen` (sensitive attributes), `Churn` (target) |
| Missing values | 11 blank `TotalCharges` values; all belong to tenure = 0 customers and are imputed to 0 (no bill history yet) |
| Split | Stratified random 70 / 15 / 15: train 4,929 · validation 1,057 · test 1,057 |
| Random seed | 42 |

**Why sensitive attributes are excluded:** gender and senior-citizen status are protected personal
characteristics. Dropping them reduces direct demographic bias but does not guarantee fairness, because
other features can correlate with them.

**Feature groups**

- Numeric (3): `tenure`, `MonthlyCharges`, `TotalCharges`.
- Categorical (14): `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`,
  `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
  `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.
- Engineered numeric (9):
  - `avg_paid_per_month` = `TotalCharges / max(tenure, 1)`; equals `MonthlyCharges` when tenure = 0.
  - `current_vs_avg_monthly` = `MonthlyCharges − avg_paid_per_month`.
  - `is_new_customer` = tenure ≤ 6 months.
  - `is_month_to_month`, `has_fiber_optic`, `is_electronic_check`, `has_autopay`.
  - `addon_count` = number of active add-ons among the six internet add-ons.
  - `support_addon_count` = active `OnlineSecurity` + `TechSupport`.

After preprocessing (12 numeric inputs after scaling, 39 one-hot columns), the network receives a dense
**51-dimensional** vector.

---

## 3. Model and training

| Item | Value |
| --- | --- |
| Architecture | Multilayer perceptron: 51 → 128 → 64 → 1 |
| Layers | Linear → BatchNorm1d → ReLU → Dropout(0.25) → Linear → BatchNorm1d → ReLU → Dropout(0.20) → Linear |
| Parameters | 15,361 |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Batch size | 64 |
| Epochs | Maximum 180; early stopping with patience 25 on validation ROC-AUC |
| Actual run | 29 epochs; best checkpoint at epoch 4 (validation ROC-AUC 0.8291) |
| Threshold tuning | Classification threshold 0.41 chosen to maximise F1 on the validation split |
| Preprocessing | Fit on training split only and reused for validation, test and inference |

The exported model is a `state_dict` (`artifacts/churn_mlp.pt`). Preprocessing (feature engineering,
imputation, scaling and one-hot encoding) is exported separately as a scikit-learn pipeline
(`artifacts/preprocessor.joblib`), so training and serving share identical transformations.

---

## 4. Held-out test performance

All numbers below are from the untouched 1,057-customer test split.

| Metric | ChurnLens MLP (threshold 0.41) | MLP at threshold 0.50 | Logistic baseline (threshold 0.50) |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.8522 | 0.8522 | 0.8529 |
| PR-AUC | 0.6600 | 0.6600 | 0.6647 |
| Accuracy | 0.7881 | 0.8023 | 0.7455 |
| Precision | 0.5848 | 0.6449 | 0.5123 |
| Recall | 0.6893 | 0.5643 | 0.8179 |
| F1 | 0.6328 | 0.6019 | 0.6300 |

**MLP confusion matrix (threshold 0.41):** TN 640 · FP 137 · FN 87 · TP 193.

**On the baseline comparison.** The baseline is a logistic regression trained on exactly the same split
and features with `class_weight="balanced"`. It matches the MLP on ROC-AUC (0.853 vs 0.852) and slightly
edges it on PR-AUC, so the MLP is **not** claimed to be more accurate. It is kept because it satisfies
the project goal of using PyTorch and gradient-based explanations; the honest baseline is reported in
the UI and in this card rather than hidden. For a production tabular system, the simpler baseline (or a
gradient-boosted tree model) would deserve serious consideration first.

**Threshold vs. risk tiers.** The 0.41 threshold decides whether `predicted_churn` is true. The UI uses
three descriptive bands independent of that threshold:

| Tier | Probability band | Meaning in the demo |
| --- | --- | --- |
| Low risk | < 35% | Protect the relationship at renewal |
| Watch | 35% – < 60% | Address the main risk signal early |
| High risk | ≥ 60% | Prioritise outreach before the next renewal window |

These bands are product choices, not validated business cut-offs.

---

## 5. Explanations

### Local explanations

Each prediction returns 20 grouped drivers computed with **Integrated Gradients** in the transformed
feature space:

- **Baseline:** a stable reference profile (24-month tenure, one-year contract, DSL, online security,
  credit-card autopay, monthly charges $55, total charges $1,320). Its churn probability is 0.0668.
- **Path:** 64 midpoint steps between the transformed baseline and the transformed customer.
- **Aggregation:** attributions for engineered and one-hot columns are summed back into 17 raw feature
  groups plus `Billing history`, `Current bill vs. history` and `Add-on bundle`.
- **Units:** percentage points of churn probability. Summing all driver values and adding the baseline
  probability reconstructs the predicted probability up to rounding (tested in the suite).
- **Completeness check:** for the high-risk sample (82.4%), summing the 20 rounded driver values
  and adding the 0.067 reference probability gives 82.1%. The 0.3 pp gap is rounding: each of the 20
  drivers is rounded to one decimal place for display. The automated test checks this invariant for the
  high-risk profile within 2 pp.

Integrated Gradients is chosen over one-at-a-time counterfactuals because raw features are correlated
and the model uses engineered ratios. Changing only `tenure` while holding `TotalCharges` fixed creates an
implausible customer and misleading attributions; interpolating in the model's transformed input space
avoids that failure mode.

### Global explanations

Permutation importance on the test set: mean drop in ROC-AUC after shuffling one raw column five times.

| Feature | Mean ROC-AUC drop | Std |
| --- | ---: | ---: |
| Total charges | 0.3517 | 0.0181 |
| Tenure | 0.1533 | 0.0149 |
| Monthly charges | 0.0349 | 0.0092 |
| Contract | 0.0259 | 0.0133 |
| Internet service | 0.0215 | 0.0019 |
| Tech support | 0.0046 | 0.0025 |
| Payment method | 0.0039 | 0.0011 |
| Streaming movies | 0.0038 | 0.0009 |

Shuffling raw columns breaks correlations between `TotalCharges`, `tenure` and the engineered ratios,
which is why total charges and tenure dominate this view. Permutation importance describes model
reliance, not real-world causality.

### Retention playbook

The action list is deterministic domain logic, not a learned component. Rules map positive drivers to
actions (for example, month-to-month contract → term-plan incentive; fiber optic → proactive service
review; electronic check → autopay switch; no tech support → support trial), ordered by the largest
positive driver. This keeps recommendations inspectable and easy to change with retention stakeholders.

---

## 6. Limitations and risks

1. **No temporal validation.** The split is random, not time-based. Real deployment should test on
   future customers to expose drift and leakage risks.
2. **Public, older dataset.** IBM's sample is widely used and may not represent current plans, prices or
   customer behaviour. Coefficients and attributions should not be generalised to another company.
3. **Baseline parity.** The MLP offers no ranking gain over logistic regression here. Its value in this
   project is demonstrating a PyTorch serving and explanation pipeline, not superior accuracy.
4. **Calibration.** Probabilities come from a sigmoid trained with BCE; no post-hoc calibrator
   (Platt/isotonic) was fitted. Tier bands should be re-checked on validation data before operational use.
5. **Fairness is not proven.** Excluding gender and senior-citizen status removes direct use of two
   sensitive attributes, but proxies and disparate impact were not measured.
6. **Explanation caveats.** Integrated Gradients explains the network relative to one chosen baseline.
   Different baselines or correlated features can change the attribution split across drivers. The
   values are associational and should never be presented to customers as reasons for a decision.
7. **Small-data, single-seed training.** One random seed was used (42); variance across seeds was not
   reported in the shipped card.
8. **Rule-based actions.** Recommendations do not estimate uplift or return on retention spend.

---

## 7. What to improve next

- Add repeated-seed or k-fold evaluation with confidence intervals.
- Calibrate probabilities and validate the risk-tier bands on a hold-out or time-based split.
- Add drift and data-quality monitoring (feature distributions, prediction distribution, delayed churn
  labels) with alerts.
- Evaluate fairness slices and consider excluding or constraining additional proxy features.
- A/B test retention actions to measure incremental lift rather than relying on churn-risk ranking.
- Compare gradient-boosted trees and a calibrated logistic model in a proper model-selection bake-off.

---

## 8. Reproducibility

```bash
python scripts/train.py
pytest -q
```

The training script reads `data/raw/Telco-Customer-Churn.csv`, uses seed 42, and rewrites
`artifacts/churn_mlp.pt`, `artifacts/preprocessor.joblib` and `artifacts/model_card.json`. The 56-test
suite checks data conversion, API contracts, batch scoring, metric consistency, threshold boundaries,
Integrated Gradients completeness and the exported static GitHub Pages bundle. A browser-side parity
check against the FastAPI service was also run on 125 profiles and the 12-row sample batch; predictions,
tiers, summaries, drivers, actions and batch results matched.
