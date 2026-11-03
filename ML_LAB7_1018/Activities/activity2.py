# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 07  -  Activity 02
#  Task             : Train and tune boosting models on an imbalanced problem.
#  Dataset          : Telco-Customer-Churn.csv
# ============================================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "Telco-Customer-Churn.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# TASK 1 - Load the CSV, show shape, first 10 rows, missing values, target
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 : LOADING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst 10 rows (a few columns):")
print(df[["customerID", "gender", "tenure", "MonthlyCharges",
          "TotalCharges", "Churn"]].head(10))

print("\nMissing values reported by pandas:", int(df.isnull().sum().sum()))

print("\nDistribution of Churn:")
print(df["Churn"].value_counts().to_string())
print("Churn rate: {:.2%}".format((df["Churn"] == "Yes").mean()))

# ---------------------------------------------------------------------------
# TASK 2 - TotalCharges is text with 11 blank values
#
#  Justification: every blank row has tenure = 0, meaning a brand new customer
#  who has not been billed yet. Their total charged so far is genuinely zero,
#  so 0 is the correct value - not the median, which would invent a billing
#  history that never happened.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 2 : FIXING TotalCharges")
print("=" * 70)

print("\nDtype before:", df["TotalCharges"].dtype)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
blanks = df["TotalCharges"].isnull()

print("Blank values found:", int(blanks.sum()))
print("Their tenure values:", sorted(df.loc[blanks, "tenure"].unique()))
print("\nEvery blank row has tenure = 0, so these are new customers who have")
print("not been billed yet. Filling with 0 is correct; the median would")
print("invent a billing history that never happened.")

df["TotalCharges"] = df["TotalCharges"].fillna(0)
print("\nDtype after :", df["TotalCharges"].dtype)
print("Missing left:", int(df["TotalCharges"].isnull().sum()))

# ---------------------------------------------------------------------------
# TASK 3 - Drop customerID, encode Churn, one-hot encode, split 80/20
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 3 : ENCODING AND SPLITTING")
print("=" * 70)

df = df.drop("customerID", axis=1)          # just an identifier, no information

y = (df["Churn"] == "Yes").astype(int)      # Yes -> 1, No -> 0
X = df.drop("Churn", axis=1)

categorical = X.select_dtypes(exclude=np.number).columns
print("\nCategorical columns to encode:", len(categorical))

X = pd.get_dummies(X, columns=list(categorical), drop_first=True, dtype=int)
print("Shape after one-hot encoding:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\nTraining samples:", len(X_train), " (churned:", int(y_train.sum()), ")")
print("Testing samples :", len(X_test), " (churned:", int(y_test.sum()), ")")

# ---------------------------------------------------------------------------
# TASK 4 - Three boosting models with default parameters
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4 : BOOSTING MODELS WITH DEFAULT PARAMETERS")
print("=" * 70)

scores = {}


def evaluate(name, model):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    scores[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, proba),
    }
    print("  {:<22} accuracy {:.4f}   F1 {:.4f}   ROC-AUC {:.4f}".format(
        name, scores[name]["Accuracy"], scores[name]["F1-score"],
        scores[name]["ROC-AUC"]))
    return model


print()
evaluate("Gradient Boosting", GradientBoostingClassifier(random_state=42))
evaluate("AdaBoost", AdaBoostClassifier(random_state=42))
xgb_default = evaluate("XGBoost (default)",
                       xgb.XGBClassifier(random_state=42, eval_metric="logloss"))

# ---------------------------------------------------------------------------
# TASK 5 - Tune XGBoost with GridSearchCV, five-fold, scoring='f1'
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : TUNING XGBOOST WITH GRIDSEARCHCV")
print("=" * 70)

param_grid = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "subsample": [0.8, 1.0],
}

total = int(np.prod([len(v) for v in param_grid.values()]))
print("\n{} combinations x 5 folds = {} fits.".format(total, total * 5))
print("f1 is used as the scoring metric, not accuracy, because the classes")
print("are imbalanced and accuracy would reward ignoring the churners.")

grid = GridSearchCV(
    xgb.XGBClassifier(random_state=42, eval_metric="logloss"),
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
)
grid.fit(X_train, y_train)

print("\nBest parameters:")
for name, value in grid.best_params_.items():
    print("  {:<16} : {}".format(name, value))
print("\nBest cross-validation F1 score: {:.4f}".format(grid.best_score_))

xgb_tuned = evaluate("XGBoost (tuned)", grid.best_estimator_)

# ---------------------------------------------------------------------------
# TASK 6 - Compare default and tuned XGBoost, plot top five features
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : COMPARISON")
print("=" * 70)

table = pd.DataFrame(scores).T
print()
print(table.to_string(float_format=lambda v: "{:.4f}".format(v)))

print("\nDefault vs tuned XGBoost:")
for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
    before = scores["XGBoost (default)"][metric]
    after = scores["XGBoost (tuned)"][metric]
    print("  {:<10} {:.4f}  ->  {:.4f}   ({:+.4f})".format(
        metric, before, after, after - before))

print("\nClassification report for the tuned model:")
print(classification_report(y_test, xgb_tuned.predict(X_test),
                            target_names=["No Churn", "Churn"], digits=4))

# Top five features
importances = pd.Series(xgb_tuned.feature_importances_, index=X.columns)
top5 = importances.sort_values(ascending=False).head(5)

print("Five most important features:")
for rank, (name, value) in enumerate(top5.items(), start=1):
    print("  {}. {:<28} {:.4f}".format(rank, name, value))

plt.figure(figsize=(9, 5))
plt.barh(top5.sort_values().index, top5.sort_values().values, color="teal")
plt.xlabel("Importance")
plt.title("Activity 2 - Five Most Important Features (tuned XGBoost)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_feature_importances.png"), dpi=120)
plt.show()

# Metric comparison chart
plt.figure(figsize=(11, 6))
metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
positions = np.arange(len(metrics))
width = 0.8 / len(table)
for i, (name, row) in enumerate(table.iterrows()):
    plt.bar(positions + i * width, [row[m] for m in metrics], width, label=name)
plt.xticks(positions + width * (len(table) - 1) / 2, metrics)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Activity 2 - Boosting Models Compared")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_model_comparison.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Why accuracy alone is misleading
# ---------------------------------------------------------------------------
majority = 1 - y_test.mean()

print("\n" + "=" * 70)
print("WHY ACCURACY ALONE IS MISLEADING")
print("=" * 70)
print(
    "\nOnly {:.1%} of customers churn. A model that predicted 'No Churn' for\n"
    "every single person would score {:.2%} accuracy while catching nobody who\n"
    "is actually leaving - useless to the company.\n\n"
    "Recall is what matters here: of all the customers who really did churn,\n"
    "how many did the model flag? The tuned model reaches a recall of {:.4f}.\n"
    "ROC-AUC is also worth reading because it judges the ranking of the\n"
    "probabilities rather than a single cut-off.".format(
        y_test.mean(), majority, scores["XGBoost (tuned)"]["Recall"])
)

print("\nPlots saved in the Plots folder.")
print("Activity 02 completed successfully.")
