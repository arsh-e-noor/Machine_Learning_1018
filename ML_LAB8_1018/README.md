# Machine Learning — Lab 08

**Name:** ARSHENOOR
**Registration No.:** 23-NTU-CS-1018
**Section:** BSCS 7th A
**Topic:** Model Evaluation — Cross Validation, Metrics, ROC/AUC, Overfitting and SMOTE

---

## Folder Structure

```
ML_LAB8_1018/
├── Dataset/
│   └── titanic.csv
├── Classwork/
│   ├── 01_model_evaluation.py
│   └── Plots/
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
cd Classwork
python3 01_model_evaluation.py
```

Paths are relative, so nothing needs editing. Plots save into `Plots/`
and the trained model is written next to the script as
`titanic_random_forest_model.joblib`.

---

## What it covers

All the code from the slides, sections A to H:

**Setup** — load titanic.csv, keep Pclass / Gender / Age / SibSp / Parch /
Fare, encode Gender, fill missing Age with the median, keep Ticket aside for
Group K-Fold. 891 rows, 683 ticket groups.

**A. Train / Validation / Test split** — Random Forest at depths 2, 4, 6, 8
and None.

| Max Depth | Training Acc | Validation Acc |
|---|---|---|
| 2 | 0.792135 | 0.792135 |
| 4 | 0.844569 | 0.837079 |
| 6 | 0.891386 | 0.825843 |
| 8 | 0.923221 | 0.837079 |
| None | 0.986891 | **0.853933** |

Best depth: None. Final test accuracy **0.7933** — well below the 0.9869
training accuracy, which is the overfitting gap.

**B. Cross-validation and metrics** — StratifiedKFold with 5 folds.

Confusion matrix `[[476, 73], [83, 259]]`
Accuracy 0.825 · Precision 0.780 · Recall 0.757 · F1 0.769 · Specificity 0.867 · ROC-AUC 0.871

**C. Six splitting methods compared**

| Method | Mean Accuracy | Std | Splits |
|---|---|---|---|
| Hold-Out | 0.810 | 0.000 | 1 |
| K-Fold | 0.815 | 0.015 | 5 |
| Stratified K-Fold | **0.825** | 0.022 | 5 |
| Repeated K-Fold | 0.819 | 0.018 | 15 |
| Time Series Split (row order demo) | 0.792 | 0.045 | 5 |
| Group K-Fold (Ticket groups) | 0.798 | 0.027 | 5 |

**D. ROC curve** — ROC-AUC 0.871

**E. Threshold comparison** — thresholds 0.1 to 0.9. Best threshold **0.5**
with F1 **0.772**. Raising the threshold pushes precision up and recall down.

**F. Overfitting and underfitting** — Decision Tree at depths 1 to 12 and
None. Training accuracy climbs to 0.9798, but cross-validation accuracy peaks
at depth 8 (0.8283) and then falls away.

**G. Class imbalance and SMOTE** — all 549 who died plus 47 survivors
(7.89% survivors). SMOTE balances one training fold from 439/37 to 439/439.

**H. Save the final model** — the model, the Gender encoder, the Age imputer
and the feature list are bundled together with joblib, then reloaded and
tested on the first passenger.

---

## Notes

- The slides run in Colab and use `display()` and `/content/titanic.csv`.
  `print()` and a relative path are used here so it runs locally.
- `imbalanced-learn` is required for SMOTE. If pip refuses with
  "externally-managed-environment", use
  `pip3 install --break-system-packages imbalanced-learn`.
- Every number above is the real output from running this script.
