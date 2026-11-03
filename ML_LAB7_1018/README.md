# Machine Learning — Lab 07

**Name:** ARSHENOOR
**Registration No.:** 23-NTU-CS-1018
**Section:** BSCS 7th A
**Topic:** Ensemble Models

---

## Folder Structure

```
ML_LAB7_1018/
├── Dataset/
│   ├── electricity.csv              (Class Work)
│   ├── water_potability.csv         (Activity 1)
│   ├── Telco-Customer-Churn.csv     (Activity 2)
│   └── insurance.csv                (Activity 3)
│
├── Classwork/
│   ├── 01_ensemble_models.py
│   └── Plots/
│
├── Activities/
│   ├── activity1.py
│   ├── activity2.py
│   ├── activity3.py
│   └── Plots/
│
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt

cd Classwork
python3 01_ensemble_models.py

cd ../Activities
python3 activity1.py
python3 activity2.py
python3 activity3.py
```

All datasets are included. Paths are relative, so nothing needs editing.

---

## Class Work — Ensemble Models (electricity dataset)

All the code from the slides, in order: loading, train/test split before
exploring, EDA (correlation heatmap, class distribution, class by day,
histograms), LabelEncoder preprocessing, the `accuracy()` helper, then
**Voting** (hard and soft), **Bagging**, **Gradient Boosting** (including
the lab idea of comparing learning_rate 0.8 against 0.1), **AdaBoost**,
**XGBoost** and **Stacking** — followed by a test set evaluation of every
model with a train/test comparison table.

**Runtime note:** SVC is the slow part — it scales badly with row count and
there are 33,984 training rows, so the voting step takes several minutes.
Everything else is quick. Plots generate into `Classwork/Plots/` on run.

---

## Activity 1 — Voting and Bagging (Water Potability)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Single Decision Tree | 0.5960 | 0.4813 | 0.4531 | **0.4668** |
| Pasting (100, no bootstrap) | 0.6723 | 0.6454 | 0.3555 | 0.4584 |
| Random Forest | 0.6631 | 0.6446 | 0.3047 | 0.4138 |
| Bagging (100, bootstrap) | 0.6494 | 0.6048 | 0.2930 | 0.3947 |
| SVC | 0.6707 | 0.7041 | 0.2695 | 0.3898 |
| Voting (soft) | 0.6707 | 0.7222 | 0.2539 | 0.3757 |
| Voting (hard) | 0.6738 | 0.7838 | 0.2266 | 0.3515 |
| Logistic Regression | 0.6098 | 0.0000 | 0.0000 | 0.0000 |

The ensembles did **not** beat the best single model on F1. Water potability
is a weak-signal dataset, and Logistic Regression collapses to predicting
"not potable" for everything, which drags the vote down instead of
correcting it.

## Activity 2 — Boosting (Telco Churn)

TotalCharges: all 11 blanks have `tenure = 0`, so they are new customers who
have not been billed yet. Filled with **0**, not the median.

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Gradient Boosting | 0.8041 | 0.5861 | 0.8451 |
| AdaBoost | 0.8020 | 0.5912 | 0.8450 |
| XGBoost (default) | 0.7793 | 0.5565 | 0.8183 |
| **XGBoost (tuned)** | 0.7984 | 0.5799 | **0.8466** |

Tuning lifted ROC-AUC from 0.8183 to 0.8466 (+0.0283).

Top features: `InternetService_Fiber optic`, `Contract_Two year`,
`Contract_One year`, `PaymentMethod_Electronic check`, `InternetService_No`.

Only 26.5% of customers churn, so a model answering "No Churn" every time
would already score 73.46% accuracy while catching nobody.

## Activity 3 — Stacking for Regression (Insurance)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Stacking** | 2,422.51 | 4,306.88 | **0.8805** |
| Gradient Boosting | 2,457.19 | 4,336.65 | 0.8789 |
| Random Forest | 2,550.67 | 4,577.74 | 0.8650 |
| Ridge (scaled) | 4,182.80 | 5,796.98 | 0.7835 |

Stacking beat the best single model by +0.0017 R².

Final estimator coefficients — **gb 0.7534**, rf 0.1565, ridge 0.0971, so the
stack trusts Gradient Boosting most.

---

## Notes

- `xgboost` is required: `pip install xgboost`
- The slides use seaborn; matplotlib is used instead so seaborn is not needed
- The slides load the electricity data with `fetch_openml`; a local CSV copy
  is included so everything runs offline
