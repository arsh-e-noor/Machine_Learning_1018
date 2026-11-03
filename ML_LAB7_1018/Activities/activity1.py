# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 07  -  Activity 01
#  Task             : Compare voting and bagging ensembles with single models.
#  Dataset          : water_potability.csv
# ============================================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "water_potability.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# TASK 1 - Load the CSV, show shape, first 10 rows, missing values, classes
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
print(missing[missing > 0].to_string())
print("Total missing:", int(missing.sum()))

print("\nClass distribution of Potability:")
print("  0 = not safe to drink :", int((df["Potability"] == 0).sum()))
print("  1 = safe to drink     :", int((df["Potability"] == 1).sum()))

# ---------------------------------------------------------------------------
# TASK 2 - Split 80/20 with stratify and random_state=42
# ---------------------------------------------------------------------------
X = df.drop("Potability", axis=1)
y = df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# ---------------------------------------------------------------------------
# TASK 3 - Fill missing values with the TRAINING median
#
#  The median is taken from the training set only and then applied to both
#  halves. Using the whole dataset would leak test information into training.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 3 : FILLING MISSING VALUES")
print("=" * 70)

for column in ["ph", "Sulfate", "Trihalomethanes"]:
    median_value = X_train[column].median()
    print("  {:<18} filled with training median {:.4f}".format(column, median_value))
    X_train[column] = X_train[column].fillna(median_value)
    X_test[column] = X_test[column].fillna(median_value)

print("\nMissing values left in training:", int(X_train.isnull().sum().sum()))
print("Missing values left in testing :", int(X_test.isnull().sum().sum()))

# ---------------------------------------------------------------------------
# TASK 4 - Single models, then hard and soft voting
#
#  LogisticRegression and SVC are distance based, so they are wrapped in a
#  pipeline with StandardScaler. RandomForest does not need scaling.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4 : SINGLE MODELS AND VOTING")
print("=" * 70)

log_reg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
svc = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
rf = RandomForestClassifier(n_estimators=100, random_state=42)

scores = {}


def evaluate(name, model, fit_X=None, fit_y=None):
    """Fit, predict and record the four metrics for one model."""
    model.fit(X_train if fit_X is None else fit_X,
              y_train if fit_y is None else fit_y)
    pred = model.predict(X_test)
    scores[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
    }
    print("  {:<34} accuracy {:.4f}   F1 {:.4f}".format(
        name, scores[name]["Accuracy"], scores[name]["F1-score"]))
    return model


print("\nSingle models:")
log_reg = evaluate("Logistic Regression", log_reg)
svc = evaluate("SVC", svc)
rf = evaluate("Random Forest", rf)

models = [('lr', log_reg), ('svc', svc), ('rf', rf)]

print("\nVoting ensembles:")
evaluate("Voting (hard)", VotingClassifier(models, voting='hard'))
evaluate("Voting (soft)", VotingClassifier(models, voting='soft'))

# ---------------------------------------------------------------------------
# TASK 5 - Bagging variants and a single decision tree
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : BAGGING AND PASTING")
print("=" * 70)
print()

evaluate("Single Decision Tree",
         DecisionTreeClassifier(random_state=42))

evaluate("Bagging (10 trees, bootstrap)",
         BaggingClassifier(DecisionTreeClassifier(random_state=42),
                           n_estimators=10, max_samples=0.5,
                           bootstrap=True, random_state=42))

evaluate("Bagging (100 trees, bootstrap)",
         BaggingClassifier(DecisionTreeClassifier(random_state=42),
                           n_estimators=100, max_samples=0.5,
                           bootstrap=True, random_state=42))

evaluate("Pasting (100 trees, no bootstrap)",
         BaggingClassifier(DecisionTreeClassifier(random_state=42),
                           n_estimators=100, max_samples=0.5,
                           bootstrap=False, random_state=42))

# ---------------------------------------------------------------------------
# TASK 6 - Comparison table, confusion matrix of the best model, conclusion
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : COMPARISON OF ALL MODELS")
print("=" * 70)

table = pd.DataFrame(scores).T.sort_values("F1-score", ascending=False)

print()
print(table.to_string(float_format=lambda v: "{:.4f}".format(v)))

best_name = table.index[0]
best_model = {
    "Logistic Regression": log_reg,
    "SVC": svc,
    "Random Forest": rf,
}.get(best_name)

if best_model is None:
    # the winner is one of the ensembles, so refit that one to plot it
    rebuild = {
        "Voting (hard)": VotingClassifier(models, voting='hard'),
        "Voting (soft)": VotingClassifier(models, voting='soft'),
        "Single Decision Tree": DecisionTreeClassifier(random_state=42),
        "Bagging (10 trees, bootstrap)":
            BaggingClassifier(DecisionTreeClassifier(random_state=42),
                              n_estimators=10, max_samples=0.5,
                              bootstrap=True, random_state=42),
        "Bagging (100 trees, bootstrap)":
            BaggingClassifier(DecisionTreeClassifier(random_state=42),
                              n_estimators=100, max_samples=0.5,
                              bootstrap=True, random_state=42),
        "Pasting (100 trees, no bootstrap)":
            BaggingClassifier(DecisionTreeClassifier(random_state=42),
                              n_estimators=100, max_samples=0.5,
                              bootstrap=False, random_state=42),
    }[best_name]
    best_model = rebuild.fit(X_train, y_train)

best_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, best_pred)

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm,
                       display_labels=["Not Potable", "Potable"]).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Activity 1 - Confusion Matrix ({})".format(best_name))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity1_confusion_matrix.png"), dpi=120)
plt.show()

# Comparison chart
plt.figure(figsize=(11, 6))
positions = np.arange(len(table))
plt.barh(positions, table["F1-score"], color="teal")
plt.yticks(positions, table.index)
plt.gca().invert_yaxis()
plt.xlabel("F1-score")
plt.title("Activity 1 - Model Comparison by F1-score")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity1_model_comparison.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Conclusion
# ---------------------------------------------------------------------------
single_best = max(["Logistic Regression", "SVC", "Random Forest",
                   "Single Decision Tree"], key=lambda n: scores[n]["F1-score"])
ensembles = [n for n in scores if n not in
             ("Logistic Regression", "SVC", "Random Forest", "Single Decision Tree")]
ensemble_best = max(ensembles, key=lambda n: scores[n]["F1-score"])

print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)
print("\nBest single model   : {} (F1 {:.4f})".format(
    single_best, scores[single_best]["F1-score"]))
print("Best ensemble model : {} (F1 {:.4f})".format(
    ensemble_best, scores[ensemble_best]["F1-score"]))

if scores[ensemble_best]["F1-score"] > scores[single_best]["F1-score"]:
    print(
        "\nThe ensemble beat the best single model. Bagging trains each tree on a\n"
        "different random half of the data, so the individual trees overfit in\n"
        "different directions and averaging them cancels much of that noise out."
    )
else:
    print(
        "\nThe ensemble did not beat the best single model here. Voting only helps\n"
        "when the models make different kinds of mistakes, and on this dataset\n"
        "the weaker members drag the vote down rather than correcting it."
    )

print("\nPlots saved in the Plots folder.")
print("Activity 01 completed successfully.")
