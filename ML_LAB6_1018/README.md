# Machine Learning — Lab 06 (Home Task)

**Name:** ARSHENOOR
**Registration No.:** 23-NTU-CS-1018
**Section:** BSCS 7th A
**Topic:** PCA and Random Forest 
---

## Folder Structure

```
ML_LAB6_1018_Homework/
│
├── Dataset/
│   ├── fashion-mnist_sample.csv    Activity 1
│   ├── heart.csv                   Activity 2
│   └── train.csv                   Activity 3 (House Prices)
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

---

## How to Run

```bash
pip install -r requirements.txt
cd Activities
python3 activity1.py
python3 activity2.py
python3 activity3.py
```

---

## Activity 1 — PCA on Fashion MNIST

Three component-selection approaches compared on 784 pixel features:

| Approach | Components Kept | Variance Retained | Reduction |
|---|---|---|---|
| `n_components=50` | 50 | 80.41% | 93.6% |
| `n_components=0.95` | 245 | 95.01% | 68.8% |
| `n_components=None` | 784 | 100.00% | 0.0% |

The first two components keep only 36.47% of the variance, which is why the
clothing classes overlap in the 2D plot.

## Activity 2 — Random Forest Classification (Heart Disease)

- 303 rows, 6 missing values filled, 4 categorical columns one-hot encoded
- Baseline test accuracy: 0.8689
- After GridSearchCV: **Accuracy 0.9180**, Precision 0.8710, Recall 0.9643, F1 0.9153
- Top three features: `thal_7.0`, `thalach`, `cp_4.0`

## Activity 3 — Random Forest Regression (House Prices)

- 1,460 rows × 81 columns, expanded to 260 after encoding
- Default model: MAE 17,742 · RMSE 29,139 · R² 0.8893
- Top five features: `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, `1stFlrSF`


---
