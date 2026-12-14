# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 09  -  Activity 01
#  Task             : Compare activation functions in the hidden layer of a
#                     neural network.
#  Dataset          : diabetes.csv  (Pima Indians Diabetes Database)
# ============================================================================

import os

# Keep TensorFlow's startup messages out of the output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "diabetes.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

# ---------------------------------------------------------------------------
# TASK 1 - Load diabetes.csv and check the shape and class counts
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("TASK 1 : LOADING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nClass counts (Outcome):")
print("  0 = no diabetes :", int((df["Outcome"] == 0).sum()))
print("  1 = diabetes    :", int((df["Outcome"] == 1).sum()))
print("  Positive rate   : {:.2%}".format(df["Outcome"].mean()))

# ---------------------------------------------------------------------------
# TASK 2 - A 0 in these columns means "missing", not a real reading.
#          Replace those zeros with the column median.
#
#  A blood pressure or BMI of exactly 0 is impossible in a living patient,
#  so these are placeholders for values that were never recorded. Left as 0
#  they would drag the scaled features towards nonsense.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 2 : REPLACING THE HIDDEN MISSING VALUES")
print("=" * 70)

zero_is_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

print("\nZeros found before cleaning:")
for column in zero_is_missing:
    print("  {:<16} {:>4}".format(column, int((df[column] == 0).sum())))

for column in zero_is_missing:
    df[column] = df[column].replace(0, np.nan)
    median_value = df[column].median()
    df[column] = df[column].fillna(median_value)
    print("  {:<16} filled with median {:.2f}".format(column, median_value))

print("\nZeros left in those columns:",
      int(sum((df[c] == 0).sum() for c in zero_is_missing)))

# ---------------------------------------------------------------------------
# TASK 3 - Split 80/20 with stratify, then scale
#          (the scaler is fitted on the training data only)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 3 : SPLITTING AND SCALING")
print("=" * 70)

X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit on training data only
X_test = scaler.transform(X_test)         # test data only gets transformed

print("\nTraining samples:", X_train.shape[0], " (positive:", int(y_train.sum()), ")")
print("Testing samples :", X_test.shape[0], " (positive:", int(y_test.sum()), ")")
print("Features        :", X_train.shape[1])
print("\nThe scaler is fitted on the training half only. Fitting it on the whole")
print("dataset would leak information about the test patients into training.")


# ---------------------------------------------------------------------------
# TASK 4 - Build the network
#
#  Dense(16) hidden layer, one output neuron with sigmoid, and
#  binary_crossentropy as the loss. This is a two-class problem, so one
#  sigmoid neuron is the right output - not softmax with several neurons.
# ---------------------------------------------------------------------------
def build_and_test(activation, seed):
    """Build, train and test one network for a given hidden activation."""
    keras.utils.set_random_seed(seed)

    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),      # 8 medical measurements
        layers.Dense(16, activation=activation),      # hidden layer
        layers.Dense(1, activation="sigmoid"),        # one probability out
    ])

    model.compile(optimizer="adam",
                  loss="binary_crossentropy",
                  metrics=["accuracy"])

    model.fit(X_train, y_train, epochs=50, verbose=0)

    return model.evaluate(X_test, y_test, verbose=0)[1]


# ---------------------------------------------------------------------------
# TASK 5 - Test relu, tanh, sigmoid and leaky_relu.
#          Each one is repeated 3 times with different seeds and averaged.
#
#  One run is not enough to judge an activation. The starting weights are
#  random, so a single number mixes the activation's real effect with luck.
#  Averaging three seeds gives a steadier comparison.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 5 : TESTING FOUR ACTIVATIONS (3 SEEDS EACH)")
print("=" * 70)

activations = ["relu", "tanh", "sigmoid", "leaky_relu"]
seeds = [1, 42, 123]

records = []

for activation in activations:
    runs = []
    for seed in seeds:
        accuracy = build_and_test(activation, seed)
        runs.append(accuracy)

    records.append({
        "Activation": activation,
        "Seed 1": runs[0],
        "Seed 42": runs[1],
        "Seed 123": runs[2],
        "Average": float(np.mean(runs)),
        "Std": float(np.std(runs)),
    })

    print("  {:<12} runs: {}   average {:.4f}".format(
        activation,
        "  ".join("{:.4f}".format(r) for r in runs),
        np.mean(runs)))

table = pd.DataFrame(records).sort_values("Average", ascending=False)

print("\nFull results:")
print(table.to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))

best = table.iloc[0]
worst = table.iloc[-1]

# ---------------------------------------------------------------------------
# TASK 6 - Bar chart of the average accuracy
# ---------------------------------------------------------------------------
ordered = table.sort_values("Average", ascending=False)

plt.figure(figsize=(9, 5.5))
bars = plt.bar(ordered["Activation"], ordered["Average"],
               yerr=ordered["Std"], capsize=6, color="teal")
for bar, value in zip(bars, ordered["Average"]):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
             "{:.4f}".format(value), ha="center", fontweight="bold")
plt.ylabel("Average test accuracy over 3 seeds")
plt.xlabel("Hidden layer activation function")
plt.title("Activity 1 - Activation Functions Compared (Pima Diabetes)")
plt.ylim(0, 1.0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity1_activation_comparison.png"), dpi=120)
plt.show()

# Every individual run, so the spread between seeds is visible
plt.figure(figsize=(9, 5.5))
positions = np.arange(len(activations))
width = 0.25
for i, seed in enumerate(seeds):
    column = "Seed {}".format(seed)
    values = [table.loc[table["Activation"] == a, column].iloc[0] for a in activations]
    plt.bar(positions + i * width, values, width, label="seed {}".format(seed))
plt.xticks(positions + width, activations)
plt.ylabel("Test accuracy")
plt.xlabel("Hidden layer activation function")
plt.title("Activity 1 - Every Individual Run")
plt.ylim(0, 1.0)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity1_individual_runs.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Three lines on which activation worked best and why
# ---------------------------------------------------------------------------
spread = best["Average"] - worst["Average"]
one_patient = 1 / len(y_test)
widest_std = table["Std"].max()

# The third line is written from the numbers this run actually produced,
# rather than assuming in advance which activation should win.
if spread <= 2 * one_patient:
    third_line = (
        "3. In practice all four land in the same place. The whole spread is\n"
        "   worth about {:.1f} patients, which is no bigger than the swing a\n"
        "   single activation shows across seeds ({:.4f} at its widest). On a\n"
        "   small, noisy medical table like this one the choice of hidden\n"
        "   activation simply is not the thing holding the accuracy back -\n"
        "   the overlap between diabetic and non-diabetic patients is."
    ).format(spread / one_patient, widest_std)
else:
    third_line = (
        "3. {} finished ahead by {:.4f}, which is about {:.1f} patients and\n"
        "   larger than the seed-to-seed swing ({:.4f} at its widest), so the\n"
        "   lead looks real rather than lucky. The usual reason is gradient\n"
        "   flow: relu-style functions pass large positive values straight\n"
        "   through and keep the gradient strong, while sigmoid squashes\n"
        "   everything into 0 to 1 and learns more slowly in 50 epochs."
    ).format(best["Activation"], spread, spread / one_patient, widest_std)

print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)
print(
    "\n1. {} came out best with an average accuracy of {:.4f}, while {} was\n"
    "   lowest at {:.4f} - a gap of {:.4f}.\n\n"
    "2. The test set holds only {} patients, so a single patient is worth\n"
    "   {:.4f} accuracy. A gap this size is roughly {:.1f} patients, so the\n"
    "   ranking should not be read as a firm winner.\n\n"
    "{}".format(
        best["Activation"], best["Average"], worst["Activation"], worst["Average"],
        spread, len(y_test), one_patient, spread / one_patient, third_line)
)

print("\nPlots saved in the Plots folder.")
print("Activity 01 completed successfully.")
