# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 09  -  Activity 03
#  Task             : Hyperband hyperparameter search and a full evaluation,
#                     compared against the Random Forest from Lab 08.
#  Dataset          : heart.csv  (Heart Disease)
# ============================================================================

import os
import shutil
import time

# Keep TensorFlow's startup messages out of the output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import keras
from keras import layers
import keras_tuner as kt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "heart.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
TUNER_DIR = os.path.join(BASE_DIR, "hb_dir")
os.makedirs(PLOT_DIR, exist_ok=True)

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 25)

# ---------------------------------------------------------------------------
# TASK 1 - Load heart.csv, count the duplicate rows, remove them and explain
#          why it matters
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 : LOADING THE DATASET AND REMOVING DUPLICATES")
print("=" * 70)
print("\nShape before cleaning:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nMissing values:", int(df.isnull().sum().sum()))

duplicate_count = int(df.duplicated().sum())
print("\ndf.duplicated().sum() ->", duplicate_count)

df = df.drop_duplicates().reset_index(drop=True)

print("Shape after removing duplicates:", df.shape)

print("\nTarget distribution:")
print("  0 = no heart disease :", int((df["target"] == 0).sum()))
print("  1 = heart disease    :", int((df["target"] == 1).sum()))

print(
    "\nWhy removing duplicates matters:\n"
    "  A repeated row can land in the training set and in the test set at the\n"
    "  same time. The model then sees the exact patient it is later tested on,\n"
    "  so the test score measures memory rather than learning and comes out\n"
    "  far too high. Removing the repeats first keeps the test set honest.\n"
    "  It also stops duplicated patients being counted several times while\n"
    "  the model is fitting, which would quietly give them extra weight."
)

# ---------------------------------------------------------------------------
# TASK 2 - Split 80/20 with stratify and scale the features
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 2 : SPLITTING AND SCALING")
print("=" * 70)

X = df.drop("target", axis=1).values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit on training data only
X_test = scaler.transform(X_test)

n_features = X_train.shape[1]

print("\nTraining samples:", X_train.shape[0], " (positive:", int(y_train.sum()), ")")
print("Testing samples :", X_test.shape[0], " (positive:", int(y_test.sum()), ")")
print("Features        :", n_features)


# ---------------------------------------------------------------------------
# TASK 3 - Hyperband search over neurons, activation and optimizer
#
#  Hyperband trains many settings for only a few epochs, throws away the weak
#  ones, and gives the survivors more epochs. That is why it gets through a
#  large search space quickly.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 3 : HYPERBAND SEARCH")
print("=" * 70)


def build_model(hp):
    model = keras.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(
            hp.Int("neurons", min_value=8, max_value=64, step=8),
            activation=hp.Choice("activation", ["relu", "tanh", "sigmoid"]),
        ),
        layers.Dense(1, activation="sigmoid"),   # binary: one probability out
    ])
    model.compile(
        optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# Start from a clean tuner directory so an old run cannot be reused
if os.path.isdir(TUNER_DIR):
    shutil.rmtree(TUNER_DIR)

keras.utils.set_random_seed(42)

tuner = kt.Hyperband(
    build_model,
    objective="val_accuracy",
    max_epochs=30,
    directory=TUNER_DIR,
    project_name="heart",
    overwrite=True,
)

print("\nSearch space:")
print("  neurons    : 8 to 64 in steps of 8")
print("  activation : relu, tanh, sigmoid")
print("  optimizer  : adam, sgd")
print("\nSearching...")

t0 = time.time()
tuner.search(X_train, y_train, validation_split=0.2, verbose=0)
t_search = time.time() - t0

best_hp = tuner.get_best_hyperparameters(1)[0]

print("\nSearch finished in {:.2f} seconds.".format(t_search))
print("\nBest settings found:")
for name in ["neurons", "activation", "optimizer"]:
    print("  {:<12} {}".format(name, best_hp.get(name)))

# ---------------------------------------------------------------------------
# TASK 4 - Retrain a fresh model with the best settings
#
#  The model Hyperband keeps may have been stopped after only a few epochs,
#  so it is retrained from scratch for the full 30 epochs. This is the fix
#  the lecture slides mention for Hyperband scoring badly.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 4 : RETRAINING WITH THE BEST SETTINGS")
print("=" * 70)

keras.utils.set_random_seed(42)

final_model = keras.Sequential([
    layers.Input(shape=(n_features,)),
    layers.Dense(best_hp.get("neurons"), activation=best_hp.get("activation")),
    layers.Dense(1, activation="sigmoid"),
])
final_model.compile(optimizer=best_hp.get("optimizer"),
                    loss="binary_crossentropy",
                    metrics=["accuracy"])

final_model.fit(X_train, y_train, epochs=30, verbose=0)

print("\nRetrained for a full 30 epochs on the whole training set.")
print("Learned parameters:", final_model.count_params())

# ---------------------------------------------------------------------------
# TASK 5 - Accuracy, precision, recall, F1 and ROC-AUC with a confusion matrix
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : FULL EVALUATION OF THE NEURAL NETWORK")
print("=" * 70)

nn_proba = final_model.predict(X_test, verbose=0).ravel()
nn_pred = (nn_proba >= 0.5).astype(int)

nn_scores = {
    "Accuracy": accuracy_score(y_test, nn_pred),
    "Precision": precision_score(y_test, nn_pred, zero_division=0),
    "Recall": recall_score(y_test, nn_pred, zero_division=0),
    "F1-score": f1_score(y_test, nn_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, nn_proba),
}

print()
for name, value in nn_scores.items():
    print("  {:<10} {:.4f}".format(name, value))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, nn_pred))

print("\nClassification Report:")
print(classification_report(y_test, nn_pred,
                            target_names=["No Disease", "Disease"], digits=4))

cm_nn = confusion_matrix(y_test, nn_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm_nn,
                       display_labels=["No Disease", "Disease"]).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Activity 3 - Confusion Matrix (Neural Network)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_confusion_matrix_nn.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# TASK 6 - Compare with the Random Forest from Lab 08 on the same split
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : COMPARISON WITH THE RANDOM FOREST FROM LAB 08")
print("=" * 70)

forest = RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(X_train, y_train)

rf_proba = forest.predict_proba(X_test)[:, 1]
rf_pred = forest.predict(X_test)

rf_scores = {
    "Accuracy": accuracy_score(y_test, rf_pred),
    "Precision": precision_score(y_test, rf_pred, zero_division=0),
    "Recall": recall_score(y_test, rf_pred, zero_division=0),
    "F1-score": f1_score(y_test, rf_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, rf_proba),
}

comparison = pd.DataFrame({
    "Neural Network": nn_scores,
    "Random Forest": rf_scores,
})
comparison["Difference"] = comparison["Neural Network"] - comparison["Random Forest"]

print()
print(comparison.to_string(float_format=lambda v: "{:+.4f}".format(v)
                           if v < 0 else "{:.4f}".format(v)))

print("\nRandom Forest confusion matrix:")
print(confusion_matrix(y_test, rf_pred))

# Side by side metric chart
metrics = list(nn_scores.keys())
positions = np.arange(len(metrics))
width = 0.36

plt.figure(figsize=(10, 5.5))
plt.bar(positions - width / 2, [nn_scores[m] for m in metrics], width,
        label="Neural Network", color="teal")
plt.bar(positions + width / 2, [rf_scores[m] for m in metrics], width,
        label="Random Forest", color="#16283C")
for i, m in enumerate(metrics):
    plt.text(i - width / 2, nn_scores[m] + 0.015, "{:.3f}".format(nn_scores[m]),
             ha="center", fontsize=8)
    plt.text(i + width / 2, rf_scores[m] + 0.015, "{:.3f}".format(rf_scores[m]),
             ha="center", fontsize=8)
plt.xticks(positions, metrics)
plt.ylim(0, 1.12)
plt.ylabel("Score")
plt.title("Activity 3 - Neural Network vs Random Forest (same split)")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_model_comparison.png"), dpi=120)
plt.show()

# ROC curves for both models
fpr_nn, tpr_nn, _ = roc_curve(y_test, nn_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)

plt.figure(figsize=(7, 6))
plt.plot(fpr_nn, tpr_nn, color="teal", linewidth=2,
         label="Neural Network (AUC = {:.3f})".format(nn_scores["ROC-AUC"]))
plt.plot(fpr_rf, tpr_rf, color="#16283C", linewidth=2,
         label="Random Forest (AUC = {:.3f})".format(rf_scores["ROC-AUC"]))
plt.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="Random guessing")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Activity 3 - ROC Curves")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity3_roc_curves.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Which is better, and which error is worse in a medical task
# ---------------------------------------------------------------------------
winner = "Random Forest" if rf_scores["ROC-AUC"] > nn_scores["ROC-AUC"] else "Neural Network"
loser = "Neural Network" if winner == "Random Forest" else "Random Forest"

tn_nn, fp_nn, fn_nn, tp_nn = cm_nn.ravel()
cm_rf = confusion_matrix(y_test, rf_pred)
tn_rf, fp_rf, fn_rf, tp_rf = cm_rf.ravel()

auc_gap = abs(nn_scores["ROC-AUC"] - rf_scores["ROC-AUC"])
one_patient = 1 / len(y_test)

if auc_gap < 2 * one_patient:
    verdict = (
        "\nNeither model is really ahead. The {} edges the ROC-AUC ({:.4f}\n"
        "against {:.4f}), but the gap is {:.4f} on a test set of only {}\n"
        "patients, where a single patient moves a score by about {:.4f}. The\n"
        "honest answer is that they are tied on this split, and running it\n"
        "again with another random_state could easily swap the order.\n\n"
    ).format(winner, max(nn_scores["ROC-AUC"], rf_scores["ROC-AUC"]),
             min(nn_scores["ROC-AUC"], rf_scores["ROC-AUC"]),
             auc_gap, len(y_test), one_patient)
else:
    verdict = (
        "\nOn ROC-AUC the {} comes out ahead ({:.4f} against {:.4f}), a gap of\n"
        "{:.4f} on {} test patients.\n\n"
    ).format(winner, max(nn_scores["ROC-AUC"], rf_scores["ROC-AUC"]),
             min(nn_scores["ROC-AUC"], rf_scores["ROC-AUC"]),
             auc_gap, len(y_test))

print("\n" + "=" * 70)
print("WHICH IS BETTER, AND WHY")
print("=" * 70)
print(
    "{}"
    "What matters more than the ranking is the size of the data. After the\n"
    "duplicates were removed only {} patients are left, and {} of those are in\n"
    "the training set. A Random Forest handles a small table of mixed medical\n"
    "measurements well because each tree only has to find simple splits. A\n"
    "neural network has {} weights to fit from {} rows, which is very little\n"
    "to learn from, so it never gets the chance to show the advantage it would\n"
    "have on a much larger dataset. For a table this size the Random Forest is\n"
    "the more sensible choice: it trains in a second and needs no tuning.\n\n"
    "Which error is worse here:\n"
    "  A false negative tells a patient who HAS heart disease that they are\n"
    "  fine, so they go home untreated. A false positive sends a healthy\n"
    "  patient for more tests - inconvenient and worrying, but not dangerous.\n"
    "  In a medical screening task the false negative is clearly the worse\n"
    "  error, so RECALL matters more than precision.\n\n"
    "  Neural Network : {} false negatives, {} false positives (recall {:.4f})\n"
    "  Random Forest  : {} false negatives, {} false positives (recall {:.4f})\n\n"
    "If this were a real screening tool the threshold would be lowered below\n"
    "0.5 to catch more of the sick patients, accepting more false alarms in\n"
    "exchange.".format(
        verdict,
        len(df), len(X_train), final_model.count_params(), len(X_train),
        fn_nn, fp_nn, nn_scores["Recall"],
        fn_rf, fp_rf, rf_scores["Recall"])
)

# Clean up the tuner's working directory
if os.path.isdir(TUNER_DIR):
    shutil.rmtree(TUNER_DIR)

print("\nPlots saved in the Plots folder.")
print("Activity 03 completed successfully.")
