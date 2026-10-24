# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 06  -  Activity 02
#  Task             : Random Forest Classification with GridSearchCV to
#                     predict whether a patient has heart disease.
#  Dataset          : heart.csv  (Heart Disease UCI)
# ============================================================================

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "heart.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# TASK 1 - Load the dataset, show shape, first 10 rows, missing values, target
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 : LOADING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst 10 rows:")
print(df.head(10))

print("\nMissing values per column:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() else "  none")
print("Total missing:", int(missing.sum()))

print("\nTarget class distribution:")
print("  0 = no heart disease :", int((df["target"] == 0).sum()))
print("  1 = heart disease    :", int((df["target"] == 1).sum()))

# ---------------------------------------------------------------------------
# TASK 2 - Clean: handle missing values and encode categorical features
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 2 : CLEANING AND ENCODING")
print("=" * 70)

# 'ca' and 'thal' carry a handful of missing entries. They are coded values
# rather than true measurements, so the most frequent value is used.
for column in df.columns:
    if df[column].isnull().any():
        filler = df[column].mode()[0]
        print("  filling {} missing value(s) in '{}' with {}".format(
            int(df[column].isnull().sum()), column, filler))
        df[column] = df[column].fillna(filler)

# cp, restecg, slope and thal are categories written as numbers. Left as plain
# numbers a tree would read them as ordered, so they are one-hot encoded.
categorical = ["cp", "restecg", "slope", "thal"]
categorical = [c for c in categorical if c in df.columns]
print("\nOne-hot encoding:", categorical)

df_encoded = pd.get_dummies(df, columns=categorical, drop_first=True, dtype=int)
print("Columns after encoding:", df_encoded.shape[1])
print("Total missing after cleaning:", int(df_encoded.isnull().sum().sum()))

# ---------------------------------------------------------------------------
# TASK 3 - Separate features and target
# ---------------------------------------------------------------------------
X = df_encoded.drop("target", axis=1)
y = df_encoded["target"]

print("\nFeatures :", X.shape)
print("Target   :", y.shape)

# ---------------------------------------------------------------------------
# TASK 4 - 80/20 split, stratified, random_state=42
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# ---------------------------------------------------------------------------
# TASK 5 - Basic Random Forest with default parameters
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : BASELINE RANDOM FOREST (default parameters)")
print("=" * 70)

baseline = RandomForestClassifier(random_state=42)
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)
baseline_accuracy = accuracy_score(y_test, baseline_pred)

print("\nTest accuracy: {:.4f}".format(baseline_accuracy))

# ---------------------------------------------------------------------------
# TASK 6 - GridSearchCV over the parameter grid from the lab sheet
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : GRIDSEARCHCV")
print("=" * 70)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"],
}

total = int(np.prod([len(v) for v in param_grid.values()]))
print("\n{} parameter combinations x 5 folds = {} fits.".format(total, total * 5))
print("This takes a couple of minutes on a laptop.")

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid.fit(X_train, y_train)

print("\nBest hyperparameters:")
for name, value in grid.best_params_.items():
    print("  {:<20} : {}".format(name, value))
print("\nBest cross-validation accuracy: {:.4f}".format(grid.best_score_))

# ---------------------------------------------------------------------------
# TASK 7 - Evaluate the best model on the test set
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 7 : EVALUATING THE BEST MODEL")
print("=" * 70)

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nAccuracy  : {:.4f}".format(accuracy))
print("Precision : {:.4f}".format(precision))
print("Recall    : {:.4f}".format(recall))
print("F1-score  : {:.4f}".format(f1))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred,
                            target_names=["No Disease", "Disease"], digits=4))

print("Baseline vs tuned test accuracy: {:.4f}  ->  {:.4f}".format(
    baseline_accuracy, accuracy))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["No Disease", "Disease"]
).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Activity 2 - Confusion Matrix (tuned Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_confusion_matrix.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# TASK 8 - Feature importances and the three most influential features
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 8 : FEATURE IMPORTANCES")
print("=" * 70)

importances = pd.Series(best_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

print("\nAll features by importance:")
print(importances.round(4).to_string())

print("\nThree most influential features:")
for rank, (name, value) in enumerate(importances.head(3).items(), start=1):
    print("  {}. {:<16} {:.4f}".format(rank, name, value))

top = importances.head(12).sort_values()
plt.figure(figsize=(9, 6))
plt.barh(top.index, top.values, color="teal")
plt.xlabel("Importance")
plt.title("Activity 2 - Random Forest Feature Importances")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_feature_importances.png"), dpi=120)
plt.show()

print("\nPlots saved in the Plots folder.")
print("Activity 02 completed successfully.")
