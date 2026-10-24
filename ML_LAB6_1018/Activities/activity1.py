# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 06  -  Activity 01
#  Task             : Apply PCA with three different component-selection
#                     approaches and compare dimensionality reduction against
#                     information retention.
#  Dataset          : Fashion MNIST  (28 x 28 grayscale, 784 pixel features)
# ============================================================================

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "Dataset")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ---------------------------------------------------------------------------
# TASK 1 - Load the dataset, show shape, first 10 rows, class distribution
#
#  If the full Kaggle file (fashion-mnist_train.csv, 60,000 rows) is placed in
#  the Dataset folder it is used automatically. Otherwise the 10,000-row
#  stratified sample shipped with this submission is used - 1,000 images per
#  class. The PCA variance curve is practically identical either way.
# ---------------------------------------------------------------------------
full_path = os.path.join(DATA_DIR, "fashion-mnist_train.csv")
sample_path = os.path.join(DATA_DIR, "fashion-mnist_sample.csv")

if os.path.exists(full_path):
    DATA_PATH = full_path
    print("Using the full Kaggle file: fashion-mnist_train.csv")
else:
    DATA_PATH = sample_path
    print("Using the 10,000-row stratified sample: fashion-mnist_sample.csv")
    print("(Drop fashion-mnist_train.csv into the Dataset folder to use all 60,000.)")

df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 70)
print("TASK 1 : LOADING THE DATASET")
print("=" * 70)
print("\nShape:", df.shape)
print("\nFirst 10 rows (first few pixel columns only):")
print(df.iloc[:10, :8])

print("\nClass distribution:")
counts = df["label"].value_counts().sort_index()
for class_id, count in counts.items():
    print("  {:<2} {:<14} {:>6}".format(class_id, CLASS_NAMES[class_id], count))

# ---------------------------------------------------------------------------
# TASK 2 - Separate features from labels, normalize, and explain scaling
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 2 : SEPARATING FEATURES AND SCALING")
print("=" * 70)

X = df.drop("label", axis=1).values
y = df["label"].values

print("\nFeature matrix :", X.shape)
print("Label vector   :", y.shape)
print("Pixel range before scaling : {} to {}".format(X.min(), X.max()))

# Normalize pixels to 0-1, then standardize
X_norm = X / 255.0
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_norm)

print("Pixel range after /255     : {:.2f} to {:.2f}".format(X_norm.min(), X_norm.max()))
print("After StandardScaler       : mean ~ {:.2f}, std ~ {:.2f}".format(
    X_scaled.mean(), X_scaled.std()))

print(
    "\nEffect of scaling:\n"
    "PCA looks for the directions of greatest variance, so any feature with a\n"
    "larger spread pulls the components towards itself. Every pixel here is\n"
    "already on the same 0-255 range, so scaling changes less than it would on\n"
    "a mixed dataset. It still matters though: edge pixels are almost always\n"
    "near zero and barely vary, while centre pixels vary a lot. Standardizing\n"
    "gives the quiet pixels an equal say, which spreads the variance over more\n"
    "components and means more components are needed to reach 95%."
)

# ---------------------------------------------------------------------------
# TASK 3 - Apply PCA with the three approaches
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 3 : THREE PCA APPROACHES")
print("=" * 70)

results = []

# --- Method 1: fixed number of components ---
pca_50 = PCA(n_components=50)
X_50 = pca_50.fit_transform(X_scaled)
var_50 = np.sum(pca_50.explained_variance_ratio_)

print("\nMethod 1 - Fixed number of components, PCA(n_components=50)")
print("  Original features          :", X_scaled.shape[1])
print("  Components retained        :", pca_50.n_components_)
print("  Cumulative variance kept   : {:.2%}".format(var_50))
results.append(["Method 1: n_components=50", X_scaled.shape[1],
                pca_50.n_components_, var_50])

# --- Method 2: percentage of variance ---
pca_95 = PCA(n_components=0.95)
X_95 = pca_95.fit_transform(X_scaled)
var_95 = np.sum(pca_95.explained_variance_ratio_)

print("\nMethod 2 - Percentage of variance, PCA(n_components=0.95)")
print("  Original features          :", X_scaled.shape[1])
print("  Components retained        :", pca_95.n_components_)
print("  Cumulative variance kept   : {:.2%}".format(var_95))
results.append(["Method 2: n_components=0.95", X_scaled.shape[1],
                pca_95.n_components_, var_95])

# --- Method 3: all components ---
pca_all = PCA(n_components=None)
X_all = pca_all.fit_transform(X_scaled)
var_all = np.sum(pca_all.explained_variance_ratio_)

print("\nMethod 3 - All components, PCA(n_components=None)")
print("  Original features          :", X_scaled.shape[1])
print("  Components retained        :", pca_all.n_components_)
print("  Cumulative variance kept   : {:.2%}".format(var_all))
results.append(["Method 3: n_components=None", X_scaled.shape[1],
                pca_all.n_components_, var_all])

# ---------------------------------------------------------------------------
# TASK 4 - Cumulative explained variance plot
# ---------------------------------------------------------------------------
cumsum = np.cumsum(pca_all.explained_variance_ratio_)

plt.figure(figsize=(9, 5.5))
plt.plot(range(1, len(cumsum) + 1), cumsum, color="teal", linewidth=2)
plt.axhline(0.95, color="red", linestyle="--", linewidth=1.2,
            label="95% variance")
plt.axvline(pca_95.n_components_, color="orange", linestyle="--", linewidth=1.2,
            label="{} components reach 95%".format(pca_95.n_components_))
plt.axvline(50, color="purple", linestyle=":", linewidth=1.2,
            label="50 components ({:.1%})".format(var_50))
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Activity 1 - Cumulative Explained Variance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity1_cumulative_variance.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# TASK 5 - Visualize in 2D using the first two components
# ---------------------------------------------------------------------------
plt.figure(figsize=(11, 7))
scatter = plt.scatter(X_all[:, 0], X_all[:, 1], c=y, cmap="tab10", s=6, alpha=0.6)
handles, _ = scatter.legend_elements()
plt.legend(handles, CLASS_NAMES, title="Clothing class",
           bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.xlabel("First Principal Component")
plt.ylabel("Second Principal Component")
plt.title("Activity 1 - Fashion MNIST on the First Two Principal Components")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "activity1_pca_2d_scatter.png"), dpi=120)
plt.show()

two_comp_var = cumsum[1]
print("\nThe first two components keep only {:.2%} of the variance, which is".format(two_comp_var))
print("why several clothing classes sit on top of each other in the 2D plot.")
print("Footwear and bags separate reasonably, but shirts, pullovers and coats")
print("overlap heavily because they share a similar outline.")

# ---------------------------------------------------------------------------
# TASK 6 - Comparison table
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TASK 6 : COMPARISON OF THE THREE APPROACHES")
print("=" * 70)

table = pd.DataFrame(results, columns=[
    "Approach", "Original Features", "Components Kept", "Variance Retained"])
table["Reduction"] = (
    1 - table["Components Kept"] / table["Original Features"]
).map("{:.1%}".format)
table["Variance Retained"] = table["Variance Retained"].map("{:.2%}".format)

print()
print(table.to_string(index=False))

print(
    "\nConclusion:\n"
    "Method 1 gives the greatest dimensionality reduction - 784 features down\n"
    "to 50 - but it throws away the most information, because the number was\n"
    "picked in advance without looking at the variance.\n\n"
    "Method 3 preserves the most information, keeping 100% of the variance,\n"
    "but it reduces nothing at all, so it defeats the purpose of running PCA.\n\n"
    "Method 2 is the sensible middle ground. It lets the data decide how many\n"
    "components are needed, keeping 95% of the information while still cutting\n"
    "the feature count substantially."
)

print("\nPlots saved in the Plots folder.")
print("Activity 01 completed successfully.")
