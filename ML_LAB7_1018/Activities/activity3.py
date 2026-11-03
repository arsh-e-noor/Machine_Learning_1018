# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 07  -  Activity 03
#  Task             : Test whether stacking beats each single regression model.
#  Dataset          : insurance.csv  (Medical Cost Personal Dataset)
# ============================================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor,
                              StackingRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "insurance.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# TASK 1 - Load the CSV, show shape, first 10 rows, missing values, charges
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 : LOADING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst 10 rows:")
print(df.head(10))

print("\nMissing values per column:")
print(df.isnull().sum().to_string())
print("Total missing:", int(df.isnull().sum().sum()))

print("\nSummary statistics of charges:")
print(df["charges"].describe().round(2).to_string())

# ---------------------------------------------------------------------------
# TASK 2 - Encode sex and smoker as 0/1, one-hot encode region, split 80/20
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 2 : ENCODING AND SPLITTING")
print("=" * 70)

data = df.copy()
data["sex"] = (data["sex"] == "male").astype(int)        # female 0, male 1
data["smoker"] = (data["smoker"] == "yes").astype(int)   # no 0, yes 1

print("\nsex    : female -> 0, male -> 1")
print("smoker : no -> 0, yes -> 1")
print("region : one-hot encoded ->", sorted(data["region"].unique()))

data = pd.get_dummies(data, columns=["region"], drop_first=True, dtype=int)

X = data.drop("charges", axis=1)
y = data["charges"]

print("\nFeature columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# ---------------------------------------------------------------------------
# TASK 3 - Train the three base models separately
#
#  Ridge is a linear model that is sensitive to feature scale, so it is
#  wrapped in a pipeline with StandardScaler. The two tree based models
#  do not need scaling.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 3 : THE THREE BASE MODELS")
print("=" * 70)

scores = {}


def evaluate(name, model):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores[name] = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }
    print("  {:<22} MAE {:>9,.2f}   RMSE {:>9,.2f}   R2 {:.4f}".format(
        name, scores[name]["MAE"], scores[name]["RMSE"], scores[name]["R2"]))
    return model


print()
ridge = evaluate("Ridge (scaled)", make_pipeline(StandardScaler(), Ridge()))
rf = evaluate("Random Forest", RandomForestRegressor(random_state=42))
gb = evaluate("Gradient Boosting", GradientBoostingRegressor(random_state=42))

# ---------------------------------------------------------------------------
# TASK 4 - Build the StackingRegressor
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4 : STACKING REGRESSOR")
print("=" * 70)

base_models = [
    ("ridge", make_pipeline(StandardScaler(), Ridge())),
    ("rf", RandomForestRegressor(random_state=42)),
    ("gb", GradientBoostingRegressor(random_state=42)),
]

stack = StackingRegressor(
    estimators=base_models,
    final_estimator=LinearRegression(),
    cv=5,
)

print()
stack = evaluate("Stacking", stack)

# ---------------------------------------------------------------------------
# TASK 5 - Comparison table
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : COMPARISON OF ALL FOUR MODELS")
print("=" * 70)

table = pd.DataFrame(scores).T.sort_values("R2", ascending=False)
print()
print(table.to_string(float_format=lambda v: "{:,.4f}".format(v)))

best_name = table.index[0]
print("\nBest model on the test set:", best_name)

best_single = max(["Ridge (scaled)", "Random Forest", "Gradient Boosting"],
                  key=lambda n: scores[n]["R2"])

if scores["Stacking"]["R2"] > scores[best_single]["R2"]:
    print("Stacking beat the best single model ({}) by {:+.4f} R2.".format(
        best_single, scores["Stacking"]["R2"] - scores[best_single]["R2"]))
else:
    print("Stacking did not beat {} (difference {:+.4f} R2).".format(
        best_single, scores["Stacking"]["R2"] - scores[best_single]["R2"]))

# ---------------------------------------------------------------------------
# TASK 6 - Final estimator coefficients and actual vs predicted plot
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : WHICH BASE MODEL DOES THE STACK TRUST MOST?")
print("=" * 70)

final = stack.final_estimator_
names = [name for name, _ in base_models]

print("\nCoefficients of the final LinearRegression:")
for name, coef in zip(names, final.coef_):
    print("  {:<8} : {: .4f}".format(name, coef))
print("  {:<8} : {: .4f}".format("intercept", final.intercept_))

trusted = names[int(np.argmax(np.abs(final.coef_)))]
print("\nThe stack leans most on '{}', which carries the largest weight.".format(trusted))
print("A larger coefficient means the meta-model relies more on that base")
print("model's prediction. A small or negative coefficient means the stack")
print("is using that model mainly to correct the others rather than to")
print("predict on its own.")

# Coefficient chart
plt.figure(figsize=(8, 5))
colors = ["teal" if c >= 0 else "indianred" for c in final.coef_]
plt.bar(names, final.coef_, color=colors)
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Coefficient in the final estimator")
plt.title("Activity 3 - How Much the Stack Trusts Each Base Model")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_stack_coefficients.png"), dpi=120)
plt.show()

# Actual vs predicted
stack_pred = stack.predict(X_test)

plt.figure(figsize=(7.5, 6.5))
plt.scatter(y_test, stack_pred, color="teal", alpha=0.6, edgecolor="k", s=40)
limits = [min(y_test.min(), stack_pred.min()), max(y_test.max(), stack_pred.max())]
plt.plot(limits, limits, "r--", linewidth=1.5, label="Perfect prediction")
plt.xlabel("Actual charges")
plt.ylabel("Predicted charges")
plt.title("Activity 3 - Actual vs Predicted Charges (Stacking)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_actual_vs_predicted.png"), dpi=120)
plt.show()

# Model comparison chart
plt.figure(figsize=(9, 5))
plt.bar(table.index, table["R2"], color="teal")
plt.ylabel("R2 on the test set")
plt.title("Activity 3 - Model Comparison")
plt.xticks(rotation=12)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_model_comparison.png"), dpi=120)
plt.show()

print("\nPlots saved in the Plots folder.")
print("Activity 03 completed successfully.")
