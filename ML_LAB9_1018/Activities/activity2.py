# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 09  -  Activity 02
#  Task             : Grid Search versus Random Search for the hyperparameters
#                     of a neural network.
#  Dataset          : train.csv  (Mobile Price Classification)
# ============================================================================

import os
import time

# Keep TensorFlow's startup messages out of the output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import keras
from keras import layers

from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from scikeras.wrappers import KerasClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "train.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# ---------------------------------------------------------------------------
# TASK 1 - Load train.csv, split features and target, split 80/20, scale
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 : LOADING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst five rows (a few columns):")
print(df[["battery_power", "ram", "px_height", "px_width",
          "int_memory", "price_range"]].head())

print("\nMissing values:", int(df.isnull().sum().sum()))

print("\nTarget distribution (price_range):")
labels = {0: "low cost", 1: "medium cost", 2: "high cost", 3: "very high cost"}
for value, count in df["price_range"].value_counts().sort_index().items():
    print("  {} = {:<15} {:>5}".format(value, labels[value], count))

X = df.drop("price_range", axis=1).values
y = df["price_range"].values

print("\nFeatures:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit on training data only
X_test = scaler.transform(X_test)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ---------------------------------------------------------------------------
# TASK 2 - A function that builds a network from a dictionary of settings
#
#  Four output neurons with softmax, because price_range has four classes.
#  scikit-learn calls this function once for every combination it tries, and
#  the "model__" prefix in the search space is what routes a value here.
# ---------------------------------------------------------------------------
def create_model(optimizer="adam", activation="relu", neurons=16):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),      # 20 phone features
        layers.Dense(neurons, activation=activation), # hidden layer
        layers.Dense(4, activation="softmax"),        # 4 price classes
    ])
    model.compile(optimizer=optimizer,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# Wrap it so scikit-learn can search over it
model = KerasClassifier(model=create_model, verbose=0, random_state=42)

# ---------------------------------------------------------------------------
# TASK 3 - The search space: 2 optimizers x 2 activations x 2 neuron counts
#          x 2 epoch counts = 16 combinations
# ---------------------------------------------------------------------------
param_grid = {
    "model__optimizer":  ["adam", "sgd"],
    "model__activation": ["relu", "tanh"],
    "model__neurons":    [16, 64],
    "epochs":            [10, 30],
}

total_combinations = int(np.prod([len(v) for v in param_grid.values()]))

print("\n" + "=" * 70)
print("TASK 3 : THE SEARCH SPACE")
print("=" * 70)
print()
for name, values in param_grid.items():
    print("  {:<20} {}".format(name, values))
print("\n  {} combinations in total.".format(total_combinations))

# ---------------------------------------------------------------------------
# TASK 4 - Grid search on all 16, random search on 5, timing both
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4a : GRID SEARCH  (all {} combinations)".format(total_combinations))
print("=" * 70)
print("\n{} combinations x 3 folds = {} trainings. This takes a few minutes.".format(
    total_combinations, total_combinations * 3))

t0 = time.time()
grid = GridSearchCV(model, param_grid, cv=3, scoring="accuracy", n_jobs=1)
grid.fit(X_train, y_train)
t_grid = time.time() - t0

grid_acc = accuracy_score(y_test, grid.best_estimator_.predict(X_test))

print("\nCombinations tried :", len(grid.cv_results_["params"]))
print("Best CV accuracy   :", round(grid.best_score_, 4))
print("Best settings      :", grid.best_params_)
print("Test accuracy      :", round(grid_acc, 4))
print("Time               :", round(t_grid, 2), "seconds")

print("\n" + "=" * 70)
print("TASK 4b : RANDOM SEARCH  (5 random combinations)")
print("=" * 70)

t0 = time.time()
random_search = RandomizedSearchCV(
    model, param_grid, n_iter=5, cv=3,
    scoring="accuracy", random_state=42, n_jobs=1
)
random_search.fit(X_train, y_train)
t_random = time.time() - t0

random_acc = accuracy_score(y_test, random_search.best_estimator_.predict(X_test))

print("\nCombinations tried :", len(random_search.cv_results_["params"]))
print("Best CV accuracy   :", round(random_search.best_score_, 4))
print("Best settings      :", random_search.best_params_)
print("Test accuracy      :", round(random_acc, 4))
print("Time               :", round(t_random, 2), "seconds")

# ---------------------------------------------------------------------------
# TASK 5 - Show the best settings in a table. Did random search find the same?
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : COMPARING THE TWO SEARCHES")
print("=" * 70)

setting_names = ["model__optimizer", "model__activation", "model__neurons", "epochs"]

comparison = pd.DataFrame([
    {
        "Method": "Grid Search",
        "Models Trained": len(grid.cv_results_["params"]) * 3,
        "Optimizer": grid.best_params_["model__optimizer"],
        "Activation": grid.best_params_["model__activation"],
        "Neurons": grid.best_params_["model__neurons"],
        "Epochs": grid.best_params_["epochs"],
        "CV Accuracy": grid.best_score_,
        "Test Accuracy": grid_acc,
        "Time (s)": t_grid,
    },
    {
        "Method": "Random Search",
        "Models Trained": len(random_search.cv_results_["params"]) * 3,
        "Optimizer": random_search.best_params_["model__optimizer"],
        "Activation": random_search.best_params_["model__activation"],
        "Neurons": random_search.best_params_["model__neurons"],
        "Epochs": random_search.best_params_["epochs"],
        "CV Accuracy": random_search.best_score_,
        "Test Accuracy": random_acc,
        "Time (s)": t_random,
    },
])

print()
print(comparison.to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))

same_settings = all(
    grid.best_params_[name] == random_search.best_params_[name]
    for name in setting_names
)

print("\nDid random search find the same settings? -> {}".format(
    "YES" if same_settings else "NO"))

if same_settings:
    print("It landed on exactly the same combination while training only {} models"
          .format(len(random_search.cv_results_["params"]) * 3))
    print("instead of {}, taking {:.0f}% of the time.".format(
        len(grid.cv_results_["params"]) * 3,
        100 * t_random / t_grid))
else:
    print("It picked a different combination. Random search only sampled {} of the"
          .format(len(random_search.cv_results_["params"])))
    print("{} options, so it can miss the single best one - but it still got"
          .format(total_combinations))
    print("within {:.4f} test accuracy of grid search using {:.0f}% of the time."
          .format(abs(grid_acc - random_acc), 100 * t_random / t_grid))

# Accuracy and time side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(comparison["Method"], comparison["Test Accuracy"], color="teal")
for i, value in enumerate(comparison["Test Accuracy"]):
    axes[0].text(i, value + 0.012, "{:.4f}".format(value),
                 ha="center", fontweight="bold")
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("Test accuracy")
axes[0].set_title("Test Accuracy")
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(comparison["Method"], comparison["Time (s)"], color="#16283C")
for i, value in enumerate(comparison["Time (s)"]):
    axes[1].text(i, value + max(comparison["Time (s)"]) * 0.02,
                 "{:.1f}s".format(value), ha="center", fontweight="bold")
axes[1].set_ylabel("Search time (seconds)")
axes[1].set_title("Time Taken")
axes[1].grid(axis="y", alpha=0.3)

fig.suptitle("Activity 2 - Grid Search vs Random Search")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_grid_vs_random.png"), dpi=120)
plt.show()

# Every combination grid search tried, sorted by score
all_results = pd.DataFrame(grid.cv_results_["params"])
all_results["CV Accuracy"] = grid.cv_results_["mean_test_score"]
all_results = all_results.sort_values("CV Accuracy", ascending=False)

print("\nAll {} combinations from grid search, best first:".format(total_combinations))
print(all_results.to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))

plt.figure(figsize=(11, 6))
positions = np.arange(len(all_results))
plt.barh(positions, all_results["CV Accuracy"], color="teal")
plt.yticks(positions, [
    "{} / {} / {} / {}ep".format(r["model__optimizer"], r["model__activation"],
                                 r["model__neurons"], r["epochs"])
    for _, r in all_results.iterrows()
], fontsize=8)
plt.gca().invert_yaxis()
plt.xlabel("Cross-validated accuracy")
plt.title("Activity 2 - All {} Combinations (optimizer / activation / neurons / epochs)".format(
    total_combinations))
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_all_combinations.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# TASK 6 - Retrain the best model and draw its confusion matrix
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : RETRAINING THE BEST MODEL")
print("=" * 70)

best = grid.best_params_
print("\nRetraining a fresh network with the best settings:")
for name in setting_names:
    print("  {:<20} {}".format(name, best[name]))

keras.utils.set_random_seed(42)

final_model = create_model(
    optimizer=best["model__optimizer"],
    activation=best["model__activation"],
    neurons=best["model__neurons"],
)
final_model.fit(X_train, y_train, epochs=best["epochs"], verbose=0)

y_pred = np.argmax(final_model.predict(X_test, verbose=0), axis=1)
final_accuracy = accuracy_score(y_test, y_pred)

print("\nFinal test accuracy: {:.4f}".format(final_accuracy))

class_names = ["Low", "Medium", "High", "Very High"]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Activity 2 - Confusion Matrix (best settings, accuracy {:.4f})".format(
    final_accuracy))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity2_confusion_matrix.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------
off_by_one = sum(cm[i][j] for i in range(4) for j in range(4) if abs(i - j) == 1)
far_wrong = sum(cm[i][j] for i in range(4) for j in range(4) if abs(i - j) > 1)

print("\n" + "=" * 70)
print("OBSERVATION")
print("=" * 70)
print(
    "\nGrid search trained {} models and random search {}, yet the gap in test\n"
    "accuracy is only {:.4f}. Random search gets most of the benefit for a\n"
    "fraction of the cost, which is why it is the sensible default once the\n"
    "search space grows beyond a handful of options.\n\n"
    "Reading the confusion matrix: {} phones were put in a neighbouring price\n"
    "band and only {} were sent two or more bands away. The mistakes sit on\n"
    "the boundaries between adjacent prices, which is what you would expect -\n"
    "a phone near the top of 'medium' and one near the bottom of 'high' have\n"
    "almost the same specifications.".format(
        len(grid.cv_results_["params"]) * 3,
        len(random_search.cv_results_["params"]) * 3,
        abs(grid_acc - random_acc), off_by_one, far_wrong)
)

print("\nPlots saved in the Plots folder.")
print("Activity 02 completed successfully.")
