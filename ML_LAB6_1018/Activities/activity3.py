# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 06  -  Activity 03
#  Task             : Random Forest Regression with GridSearchCV to predict
#                     house sale prices.
#  Dataset          : train.csv  (House Prices: Advanced Regression Techniques)
# ============================================================================

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "train.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# TASK 1 & 2 - Load the data and describe it
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 & 2 : LOADING AND INSPECTING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst 10 rows (a few columns):")
print(df[["Id", "MSZoning", "LotArea", "OverallQual", "YearBuilt", "SalePrice"]].head(10))

missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\nColumns containing missing values:", len(missing))
print(missing.head(15).to_string())

print("\nSummary statistics of SalePrice:")
print(df["SalePrice"].describe().round(2).to_string())

# ---------------------------------------------------------------------------
# TASK 3 - Separate features and target, drop Id
# ---------------------------------------------------------------------------
y = df["SalePrice"]
X = df.drop(columns=["SalePrice", "Id"])   # Id is just a row number

print("\nFeatures after dropping Id and SalePrice:", X.shape)

# ---------------------------------------------------------------------------
# TASK 4 - Handle missing values and encode categorical variables
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4 : PREPROCESSING")
print("=" * 70)

numeric_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(exclude=np.number).columns

print("\nNumerical columns  :", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))

# Numeric gaps: use the median, which is not dragged around by outliers.
X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())

# For most categorical columns in this dataset a blank means "this house does
# not have that feature" (no garage, no basement, no pool), so it becomes its
# own category rather than being guessed at.
X[categorical_cols] = X[categorical_cols].fillna("None")

X = pd.get_dummies(X, columns=list(categorical_cols), drop_first=True, dtype=int)

print("Shape after one-hot encoding:", X.shape)
print("Missing values remaining    :", int(X.isnull().sum().sum()))

# ---------------------------------------------------------------------------
# TASK 5 - 80/20 split
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# ---------------------------------------------------------------------------
# TASK 6 - Baseline Random Forest with default parameters
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : BASELINE RANDOM FOREST (default parameters)")
print("=" * 70)

baseline = RandomForestRegressor(random_state=42, n_jobs=-1)
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_mae = mean_absolute_error(y_test, baseline_pred)
baseline_mse = mean_squared_error(y_test, baseline_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_r2 = r2_score(y_test, baseline_pred)

print("\nMAE  : {:>12,.2f}".format(baseline_mae))
print("MSE  : {:>12,.2f}".format(baseline_mse))
print("RMSE : {:>12,.2f}".format(baseline_rmse))
print("R2   : {:>12.4f}".format(baseline_r2))

# ---------------------------------------------------------------------------
# TASK 7 - GridSearchCV over the parameter grid from the lab sheet
#
#  WARNING: 48 combinations x 5 folds = 240 forest fits on 1,168 rows with
#  roughly 280 encoded columns. Expect this to run for several minutes.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 7 : GRIDSEARCHCV")
print("=" * 70)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": [0.7, 1.0],
}

total = int(np.prod([len(v) for v in param_grid.values()]))
print("\n{} parameter combinations x 5 folds = {} fits.".format(total, total * 5))
print("This step takes several minutes. Please let it run.")

grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
)
grid.fit(X_train, y_train)

print("\nBest hyperparameters:")
for name, value in grid.best_params_.items():
    print("  {:<20} : {}".format(name, value))

# GridSearchCV reports the NEGATIVE MSE, so flip the sign to read it
best_cv_mse = -grid.best_score_
best_cv_rmse = np.sqrt(best_cv_mse)

print("\nBest cross-validation score (negative MSE) : {:,.2f}".format(grid.best_score_))
print("Converted to positive MSE                  : {:,.2f}".format(best_cv_mse))
print("Cross-validation RMSE                      : {:,.2f}".format(best_cv_rmse))

# ---------------------------------------------------------------------------
# TASK 8 - Evaluate the tuned model on the test set
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 8 : EVALUATING THE TUNED MODEL")
print("=" * 70)

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMAE  : {:>12,.2f}".format(mae))
print("MSE  : {:>12,.2f}".format(mse))
print("RMSE : {:>12,.2f}".format(rmse))
print("R2   : {:>12.4f}".format(r2))

# ---------------------------------------------------------------------------
# TASK 9 - Compare the default and optimized models
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 9 : DEFAULT vs OPTIMIZED")
print("=" * 70)

comparison = pd.DataFrame(
    [
        {"Model": "Default", "MAE": baseline_mae, "MSE": baseline_mse,
         "RMSE": baseline_rmse, "R2": baseline_r2},
        {"Model": "Optimized", "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2},
    ]
)

print()
print(comparison.to_string(index=False, float_format=lambda v: "{:,.4f}".format(v)))

change = r2 - baseline_r2
print("\nChange in R2 after tuning: {:+.4f}".format(change))
if change > 0:
    print("Tuning helped, though only modestly - Random Forests work reasonably")
    print("well out of the box, so the grid usually buys small gains rather than")
    print("dramatic ones.")
else:
    print("Tuning did not improve the test score here. The default settings were")
    print("already close to the best this grid can offer, and cross-validation")
    print("picks the parameters that suit the training folds, not the test set.")

# ---------------------------------------------------------------------------
# TASK 10 - Actual vs predicted, and the five most important features
# ---------------------------------------------------------------------------
plt.figure(figsize=(7.5, 6.5))
plt.scatter(y_test, y_pred, color="teal", alpha=0.6, edgecolor="k", s=40)
limits = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(limits, limits, "r--", linewidth=1.5, label="Perfect prediction")
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.title("Activity 3 - Actual vs Predicted House Prices")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_actual_vs_predicted.png"), dpi=120)
plt.show()

importances = pd.Series(best_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

print("\nFive most influential features:")
for rank, (name, value) in enumerate(importances.head(5).items(), start=1):
    print("  {}. {:<18} {:.4f}".format(rank, name, value))

top5 = importances.head(5).sort_values()
plt.figure(figsize=(9, 5))
plt.barh(top5.index, top5.values, color="teal")
plt.xlabel("Importance")
plt.title("Activity 3 - Five Most Important Features")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_feature_importances.png"), dpi=120)
plt.show()

print("\nPlots saved in the Plots folder.")
print("Activity 03 completed successfully.")
