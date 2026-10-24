# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 06  -  Classwork 01
#  Topic            : Principal Component Analysis (PCA)
#  Dataset          : Wine and Digits (both built into sklearn)
# ============================================================================

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 2.1 - Loading the data
# ---------------------------------------------------------------------------
wine = load_wine()

X = wine.data
y = wine.target
feat_names = wine.feature_names
target_names = wine.target_names

print("Original dataset shape:", X.shape)
print("Target shape:", y.shape)
print("Feature names:", feat_names)
print("Target names:", target_names)

# ---------------------------------------------------------------------------
# 2.2 - Applying PCA
# ---------------------------------------------------------------------------
# Step 1: Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 2: Reduce the data to two principal components
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_scaled)

print("\nOriginal dataset shape:", X.shape)
print("Reduced dataset shape:", X_reduced.shape)

# ---------------------------------------------------------------------------
# 2.3 - Visualizing the Principal Components
# ---------------------------------------------------------------------------
wine_colors = ['orangered', 'darkred', 'crimson']

plt.figure(figsize=(10, 6))

for class_num, color, target_name in zip([0, 1, 2], wine_colors, target_names):
    plt.scatter(
        X_reduced[y == class_num, 0],
        X_reduced[y == class_num, 1],
        color=color,
        label=target_name,
        alpha=0.7
    )

plt.title('PCA of Wine Dataset')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_pca_wine_scatter.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 2.4 - Interpreting the Principal Components
# ---------------------------------------------------------------------------
print("\nPrincipal component loadings:")
print(pca.components_)

print("\nShape of principal components:", pca.components_.shape)

# Heatmap of the loadings (matplotlib version of the slide's sns.heatmap)
plt.figure(figsize=(14, 5))
plt.imshow(pca.components_, cmap='viridis', aspect='auto')
plt.colorbar()
plt.xticks(range(len(feat_names)), feat_names, rotation=45, ha='right')
plt.yticks([0, 1], ['First Component', 'Second Component'])
plt.title('PCA Component Loadings')
plt.xlabel('Original Features')
plt.ylabel('Principal Components')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_pca_component_loadings.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 2.5 - Explained Variance Ratio
# ---------------------------------------------------------------------------
print("\nExplained variance:")
print(pca.explained_variance_)

print("\nExplained variance ratio:")
print(pca.explained_variance_ratio_)

print("\nVariance explained by first component:",
      round(pca.explained_variance_ratio_[0] * 100, 2), "%")

print("Variance explained by second component:",
      round(pca.explained_variance_ratio_[1] * 100, 2), "%")

print("Total variance explained by two components:",
      round(np.sum(pca.explained_variance_ratio_) * 100, 2), "%")

print("\nAfter scaling no single feature dominates, so the variance is shared")
print("between the components. On the raw unscaled data 'proline' has by far")
print("the largest scale and would push the first component to about 99.8%.")

# ---------------------------------------------------------------------------
# 2.6 - Choosing the Number of Components
# ---------------------------------------------------------------------------
# Apply PCA using all components
pca_2 = PCA()
pca_2.fit(X_scaled)

exp_var_ratio = pca_2.explained_variance_ratio_
cumsum = np.cumsum(exp_var_ratio)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumsum) + 1), cumsum, marker='o')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Cumulative Explained Variance')
plt.xticks(range(1, len(cumsum) + 1))
plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_cumulative_variance.png"), dpi=120)
plt.show()

# Keep enough components to explain at least 96% of variance
pca_3 = PCA(n_components=0.96)
X_reduced_96 = pca_3.fit_transform(X_scaled)

print("\nNumber of components selected:", pca_3.n_components_)
print("Total explained variance:", np.sum(pca_3.explained_variance_ratio_))
print("Reduced dataset shape:", X_reduced_96.shape)

# ---------------------------------------------------------------------------
# 3 - PCA for Digits Visualization
# ---------------------------------------------------------------------------
digits = load_digits()

digits_data = digits.data
digits_target = digits.target

print("\nOriginal Digits dataset shape:", digits_data.shape)

# Reduce the digit images to two components
dig_pca = PCA(n_components=2)
digit_reduced = dig_pca.fit_transform(digits_data)

print("Reduced Digits dataset shape:", digit_reduced.shape)

plt.figure(figsize=(10, 6))

scatter = plt.scatter(
    digit_reduced[:, 0],
    digit_reduced[:, 1],
    c=digits_target,
    cmap='jet',
    edgecolors='none'
)

plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('PCA Visualization of Digits Dataset')
plt.colorbar(scatter, label='Digit Class')
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_pca_digits_scatter.png"), dpi=120)
plt.show()

print("\nDigits explained variance ratio:")
print(dig_pca.explained_variance_ratio_)

print("Total variance explained by two components:",
      round(np.sum(dig_pca.explained_variance_ratio_) * 100, 2), "%")

print("\nTwo components keep only about 28% of the variance here, which is why")
print("the digit classes overlap so much in the 2D plot.")

print("\nClasswork 01 completed successfully.")
