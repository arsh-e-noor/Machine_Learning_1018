# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 07  -  Class Work
# ============================================================================

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from sklearn.ensemble import (VotingClassifier, RandomForestClassifier,
                              BaggingClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Dataset", "electricity.csv")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# LOADING THE DATA
# ---------------------------------------------------------------------------
elec_df = pd.read_csv(DATA_PATH)

print("Data shape:", elec_df.drop('class', axis=1).shape)
print("Feature names:", list(elec_df.drop('class', axis=1).columns))
print("Target names: ['class']")

# ---------------------------------------------------------------------------
# SPLITTING THE DATA
#
# We split before exploring, so the test set stays untouched until the
# final evaluation.
# ---------------------------------------------------------------------------
train_data, test_data = train_test_split(
    elec_df, test_size=0.25, random_state=20
)

print("\nTraining samples:", len(train_data))
print("Testing samples:", len(test_data))

# ---------------------------------------------------------------------------
# QUICK LOOK AT THE DATA
# ---------------------------------------------------------------------------
print("\nFirst ten rows of the training data:")
print(train_data.head(10))

print("\nDataset information:")
train_data.info()

print("\nSummary statistics:")
print(train_data.describe())

print("\nMissing values:")
print(train_data.isnull().sum())

# ---------------------------------------------------------------------------
# CORRELATION HEATMAP
# ---------------------------------------------------------------------------
corr = train_data.corr(numeric_only=True)

plt.figure(figsize=(12, 7))
plt.imshow(corr, cmap='crest' if False else 'YlGnBu', vmin=-1, vmax=1)
plt.colorbar()
labels = corr.columns
plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
plt.yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        plt.text(j, i, format(corr.iloc[i, j], ".2f"), ha="center",
                 va="center", fontsize=8,
                 color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_correlation_heatmap.png"), dpi=120)
plt.show()

print("\nNo pair of features is strongly correlated.")
print("Strongest pairs: nswdemand and vicdemand, vicdemand and transfer.")
print("'class' is missing from the heatmap because it is still text.")

# ---------------------------------------------------------------------------
# CLASS DISTRIBUTION
# ---------------------------------------------------------------------------
counts = train_data['class'].value_counts()

plt.figure(figsize=(9, 6))
plt.bar(counts.index.astype(str), counts.values, color="#4C72B0")
plt.title("Class Distribution")
plt.xlabel("class")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_class_distribution.png"), dpi=120)
plt.show()

print("\nClass counts in the training data:")
print(counts.to_string())
print("DOWN is more common than UP, so the classes are mildly imbalanced")
print("and accuracy alone can hide a bias toward DOWN.")

# ---------------------------------------------------------------------------
# CLASS BY DAY OF WEEK
# ---------------------------------------------------------------------------
table = train_data.groupby(['day', 'class']).size().unstack(fill_value=0)
positions = np.arange(len(table.index))
width = 0.8 / len(table.columns)

plt.figure(figsize=(13, 8))
for i, level in enumerate(table.columns):
    plt.bar(positions + i * width, table[level].values, width, label=str(level))
plt.xticks(positions + width * (len(table.columns) - 1) / 2, table.index)
plt.title("Class by Day of Week")
plt.xlabel("day")
plt.ylabel("count")
plt.legend(title="class")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_class_by_day.png"), dpi=120)
plt.show()

print("\nUP and DOWN counts per day:")
print(table.to_string())
print("DOWN outnumbers UP on every day, so 'day' carries some information.")

# ---------------------------------------------------------------------------
# FEATURE HISTOGRAMS
# ---------------------------------------------------------------------------
train_data.hist(bins=50, figsize=(15, 10))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_feature_histograms.png"), dpi=120)
plt.show()

print("\nnswprice and vicprice are concentrated near 0.")
print("vicdemand and transfer have a large spike at one repeated value.")
print("nswdemand is roughly bell shaped and period is uniform.")

# ---------------------------------------------------------------------------
# PREPROCESSING
#
# DOWN becomes 0 and UP becomes 1. Tree based models do not need feature
# scaling, so 'day' is left as it is.
# ---------------------------------------------------------------------------
X_train = train_data.drop('class', axis=1)
y_train = train_data['class']

label_enc = LabelEncoder()
y_train_prepared = label_enc.fit_transform(y_train)

print("\nLabel encoder classes:", label_enc.classes_)

# 'day' is stored as a category, so a numeric copy is made for the models
# that cannot handle categories directly.
X_train_num = X_train.copy()
X_train_num['day'] = X_train_num['day'].astype(int)


# ---------------------------------------------------------------------------
# ACCURACY HELPER
#
# We reuse this small function to score every ensemble below.
# ---------------------------------------------------------------------------
def accuracy(model, data, labels):
    predictions = model.predict(data)
    acc = accuracy_score(labels, predictions)

    return acc


results = {}


def report(name, model, data, labels):
    """Print the training accuracy of a model and remember it."""
    acc = accuracy(model, data, labels)
    results[name] = acc
    print("{:<22} training accuracy: {:.4f}".format(name, acc))
    return acc


# ---------------------------------------------------------------------------
# VOTING CLASSIFIER
#
# Hard voting: each model predicts a label and the majority wins.
# Soft voting: the predicted probabilities are averaged instead.
#
# NOTE ON SPEED: SVC is the slow part here. It scales badly with the number
# of rows, so fitting it on all 33,984 training rows takes a few minutes.
# Everything else in this file is comparatively quick.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("VOTING CLASSIFIER")
print("=" * 70)

models = [('lr', LogisticRegression(max_iter=1000)),
          ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
          ('svc', SVC(probability=True, random_state=42))]

voting_hard = VotingClassifier(models, voting='hard')
voting_soft = VotingClassifier(models, voting='soft')

print("\nFitting the voting classifiers (this is the slow step)...")
start = time.time()
voting_hard.fit(X_train_num, y_train_prepared)
voting_soft.fit(X_train_num, y_train_prepared)
print("done in {:.1f} seconds".format(time.time() - start))

print()
report("Voting (hard)", voting_hard, X_train_num, y_train_prepared)
report("Voting (soft)", voting_soft, X_train_num, y_train_prepared)

print("\nDifferent model types make different mistakes, which is why voting")
print("can do better than any single model on its own.")

# ---------------------------------------------------------------------------
# BAGGING CLASSIFIER
#
# Each tree sees 50% of the rows and 50% of the features. n_estimators is
# not set, so the default is used. bootstrap=False means sampling without
# replacement, which is pasting rather than true bagging.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("BAGGING CLASSIFIER")
print("=" * 70)
print()

bag_classifier = BaggingClassifier(
    DecisionTreeClassifier(class_weight='balanced'),
    max_samples=0.5, max_features=0.5, bootstrap=False
)

bag_classifier.fit(X_train, y_train_prepared)
report("Bagging", bag_classifier, X_train, y_train_prepared)

# ---------------------------------------------------------------------------
# GRADIENT BOOSTING
#
# Trees are trained in sequence and each one corrects the errors of the
# trees before it. learning_rate=0.8 is fairly high.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("GRADIENT BOOSTING")
print("=" * 70)
print()

grad_boost_clf = GradientBoostingClassifier(
    n_estimators=500,
    learning_rate=0.8,
    random_state=42,
    max_depth=2
)

grad_boost_clf.fit(X_train, y_train_prepared)
report("Gradient Boosting", grad_boost_clf, X_train, y_train_prepared)

# Lab idea from the slides: try a lower learning rate and compare.
grad_boost_slow = GradientBoostingClassifier(
    n_estimators=500,
    learning_rate=0.1,
    random_state=42,
    max_depth=2
)
grad_boost_slow.fit(X_train, y_train_prepared)
report("Grad Boosting lr=0.1", grad_boost_slow, X_train, y_train_prepared)

# ---------------------------------------------------------------------------
# ADABOOST
#
# Samples that a tree gets wrong receive a higher weight for the next tree,
# and the final prediction is a weighted vote of all the trees.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ADABOOST")
print("=" * 70)
print()

adaboost_clf = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=3, class_weight='balanced'),
    n_estimators=300,
    learning_rate=0.5
)

adaboost_clf.fit(X_train, y_train_prepared)
report("AdaBoost", adaboost_clf, X_train, y_train_prepared)

# ---------------------------------------------------------------------------
# XGBOOST
#
# eXtreme Gradient Boosting: an optimised version of gradient boosting.
# It is not part of scikit-learn, so install it with: pip install xgboost
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("XGBOOST")
print("=" * 70)
print()

import xgboost as xgb

xgb_clf = xgb.XGBClassifier()
xgb_clf.fit(X_train_num, y_train_prepared)
report("XGBoost", xgb_clf, X_train_num, y_train_prepared)

# ---------------------------------------------------------------------------
# STACKING
#
# Several different models are trained on the same data, and a final model
# (the meta-learner) learns how to combine their predictions. It is trained
# on cross-validated predictions so that nothing leaks.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STACKING")
print("=" * 70)
print()

base_models = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('dt', DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('lr', LogisticRegression(max_iter=1000)),
]

stack_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5
)

stack_clf.fit(X_train_num, y_train_prepared)
report("Stacking", stack_clf, X_train_num, y_train_prepared)

# ---------------------------------------------------------------------------
# EVALUATING ON THE TEST SET
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TEST SET EVALUATION")
print("=" * 70)

X_test = test_data.drop('class', axis=1)
y_test = test_data['class']

y_test_prepared = label_enc.transform(y_test)

X_test_num = X_test.copy()
X_test_num['day'] = X_test_num['day'].astype(int)

test_scores = {
    "Voting (hard)": accuracy(voting_hard, X_test_num, y_test_prepared),
    "Voting (soft)": accuracy(voting_soft, X_test_num, y_test_prepared),
    "Bagging": accuracy(bag_classifier, X_test, y_test_prepared),
    "Gradient Boosting": accuracy(grad_boost_clf, X_test, y_test_prepared),
    "Grad Boosting lr=0.1": accuracy(grad_boost_slow, X_test, y_test_prepared),
    "AdaBoost": accuracy(adaboost_clf, X_test, y_test_prepared),
    "XGBoost": accuracy(xgb_clf, X_test_num, y_test_prepared),
    "Stacking": accuracy(stack_clf, X_test_num, y_test_prepared),
}

comparison = pd.DataFrame({
    "Model": list(test_scores.keys()),
    "Train Accuracy": [results[name] for name in test_scores],
    "Test Accuracy": list(test_scores.values()),
})
comparison["Gap"] = comparison["Train Accuracy"] - comparison["Test Accuracy"]
comparison = comparison.sort_values("Test Accuracy", ascending=False)

print()
print(comparison.to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))

best = comparison.iloc[0]
print("\nBest model on the test set: {} ({:.4f})".format(
    best["Model"], best["Test Accuracy"]))

print(
    "\nThe 'Gap' column is worth reading. A model with a very high training\n"
    "accuracy but a much lower test accuracy has memorised the training rows\n"
    "rather than learning the pattern, which is overfitting."
)

# Comparison chart
plt.figure(figsize=(11, 6))
positions = np.arange(len(comparison))
width = 0.38
plt.bar(positions - width / 2, comparison["Train Accuracy"], width,
        label="Train", color="#16283C")
plt.bar(positions + width / 2, comparison["Test Accuracy"], width,
        label="Test", color="teal")
plt.xticks(positions, comparison["Model"], rotation=20, ha="right")
plt.ylim(0, 1.05)
plt.ylabel("Accuracy")
plt.title("Ensemble Models - Train vs Test Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_model_comparison.png"), dpi=120)
plt.show()

print("\nPlots saved in the Plots folder.")
print("Class Work completed successfully.")
