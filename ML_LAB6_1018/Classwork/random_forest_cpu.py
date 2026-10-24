# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 06  -  Classwork 02
#  Topic            : Random Forests for Regression
#  Dataset          : machine.data  (UCI Computer Hardware / CPU performance)
# ============================================================================

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "machine.data")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 2 - Loading the data
# ---------------------------------------------------------------------------
columns = [
    "vendor", "model", "MYCT", "MMIN", "MMAX",
    "CACH", "CHMIN", "CHMAX", "PRP", "ERP"
]

data = pd.read_csv(DATA_PATH, names=columns)

print("First five rows:")
print(data.head())

print("\nDataset shape:", data.shape)
print("\nMissing values:")
print(data.isnull().sum())

# ---------------------------------------------------------------------------
# 3 - Data visualization
# ---------------------------------------------------------------------------
data.hist(figsize=(12, 8), bins=15)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_feature_histograms.png"), dpi=120)
plt.show()

# Correlation between numerical columns
correlation = data.select_dtypes(include=np.number).corr()

print("\nCorrelation with PRP:")
print(correlation["PRP"].sort_values(ascending=False))

# Correlation heatmap (matplotlib version of the slide's sns.heatmap)
plt.figure(figsize=(10, 7))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
labels = correlation.columns
plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
plt.yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        plt.text(j, i, format(correlation.iloc[i, j], ".2f"),
                 ha="center", va="center", fontsize=8)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_correlation_heatmap.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 4 - Features and target
# ---------------------------------------------------------------------------
# Predict PRP using hardware characteristics
X = data.drop(columns=["PRP", "ERP", "vendor", "model"])
y = data["PRP"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

# ---------------------------------------------------------------------------
# 5 - Splitting the data
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ---------------------------------------------------------------------------
# 6 - Training an initial forest
# ---------------------------------------------------------------------------
forest_reg = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

forest_reg.fit(X_train, y_train)

y_train_pred = forest_reg.predict(X_train)

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

print("\nInitial Training Results")
print("Training RMSE:", round(train_rmse, 2))
print("Training R2 Score:", round(train_r2, 4))

# ---------------------------------------------------------------------------
# Test set performance
#
# The slide stops at the training scores. They look very high because a forest
# can fit its own training data closely, so the test scores are printed too -
# they are the ones that show how the model handles unseen machines.
# ---------------------------------------------------------------------------
y_test_pred = forest_reg.predict(X_test)

test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print("\nTest Results")
print("Test RMSE:", round(test_rmse, 2))
print("Test R2 Score:", round(test_r2, 4))

# Actual vs predicted
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_test_pred, color="teal", alpha=0.7, edgecolor="k")
limits = [min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())]
plt.plot(limits, limits, "r--", linewidth=1.5, label="Perfect prediction")
plt.xlabel("Actual PRP")
plt.ylabel("Predicted PRP")
plt.title("Random Forest - Actual vs Predicted PRP")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_actual_vs_predicted.png"), dpi=120)
plt.show()

# Feature importances
importances = pd.Series(forest_reg.feature_importances_, index=X.columns)
importances = importances.sort_values()

print("\nFeature importances:")
print(importances.sort_values(ascending=False).round(4).to_string())

plt.figure(figsize=(8, 5))
plt.barh(importances.index, importances.values, color="teal")
plt.xlabel("Importance")
plt.title("Random Forest - Feature Importances")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_feature_importances.png"), dpi=120)
plt.show()

print("\nClasswork 02 completed successfully.")
