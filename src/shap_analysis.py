"""
shap_analysis.py — Fixed v3 (FIX 1: seeds at top)
"""

# FIX 1: Reproducibility seeds
import random
SEED = 42
random.seed(SEED)

import os
import numpy as np
np.random.seed(SEED)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
import warnings
warnings.filterwarnings("ignore")

os.makedirs("results/shap", exist_ok=True)

try:
    import shap
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap==0.46.0", "-q"])
    import shap

CLASS_LABELS  = ["Early Blight", "Late Blight", "Healthy"]
CLASS_COLORS  = ["#c0392b", "#8e44ad", "#27ae60"]

X_train = np.load("processed/X_train_final.npy")
y_train = np.load("processed/y_train.npy").astype(int)
X_val   = np.load("processed/X_val_final.npy")
y_val   = np.load("processed/y_val.npy").astype(int)

n_features    = X_train.shape[1]
feature_names = [f"PC{i+1}" for i in range(n_features)]

print("=" * 60)
print("   SHAP FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)
print(f"\nFeatures (PCA components) : {n_features}")
print(f"Train samples             : {X_train.shape[0]}")
print(f"Validation samples        : {X_val.shape[0]}")

print("\n── Training SVM ──")
svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
svm.fit(X_train, y_train)
print(f"  SVM validation accuracy: {svm.score(X_val, y_val):.4f}")

print("\n── Computing SHAP values ──")
background = shap.kmeans(X_train, 30)

np.random.seed(42)
explain_idx = []
for cls in range(3):
    cls_idx = np.where(y_val == cls)[0]
    chosen  = np.random.choice(cls_idx, min(30, len(cls_idx)), replace=False)
    explain_idx.extend(chosen.tolist())

X_explain = X_val[explain_idx]
explainer   = shap.KernelExplainer(svm.predict_proba, background)
shap_values = explainer.shap_values(X_explain, nsamples=100)

print(f"  Raw shape per class: {np.array(shap_values[0]).shape}")

# Fix shape to ensure (n_samples, n_features)
fixed_shap = []
for c in range(3):
    sv = np.array(shap_values[c])
    if sv.ndim == 2 and sv.shape[0] == n_features and sv.shape[1] != n_features:
        sv = sv.T
    fixed_shap.append(sv)

print(f"  Fixed shape per class: {fixed_shap[0].shape}")

# ── Plot 1: Bar charts per class ──
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle(
    "SHAP Feature Importance — SVM Classifier\nPCA Feature Contributions to Potato Disease Classification",
    fontsize=13, fontweight="bold", color="#2c3e50"
)

for ax, c, cls_name, color in zip(axes, range(3), CLASS_LABELS, CLASS_COLORS):
    sv       = fixed_shap[c]
    mean_abs = np.abs(sv).mean(axis=0)
    order    = np.argsort(mean_abs)[::-1]
    top_n    = min(n_features, 9)
    top_feat = [feature_names[i] for i in order[:top_n]]
    top_vals = mean_abs[order[:top_n]]

    bars = ax.barh(range(top_n), top_vals[::-1], color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_feat[::-1], fontsize=10)
    ax.set_xlabel("Mean |SHAP value|", fontsize=10)
    ax.set_title(cls_name, fontsize=11, fontweight="bold", color=color)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, top_vals[::-1]):
        ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=8.5, color="#333")

plt.tight_layout()
plt.savefig("results/shap/shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[OK] Saved: results/shap/shap_summary_beeswarm.png")

# ── Plot 2: Comparison bar ──
mean_shap_per_class = np.array([np.abs(fixed_shap[c]).mean(axis=0) for c in range(3)])

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#fafafa")
x = np.arange(n_features)
width = 0.26
for i, (cls, color) in enumerate(zip(CLASS_LABELS, CLASS_COLORS)):
    ax.bar(x + i*width, mean_shap_per_class[i], width, label=cls,
           color=color, alpha=0.85, edgecolor="white", linewidth=0.6)
ax.set_xticks(x + width)
ax.set_xticklabels(feature_names, fontsize=10)
ax.set_xlabel("PCA Component", fontsize=11)
ax.set_ylabel("Mean |SHAP value|", fontsize=11)
ax.set_title("Per-Class SHAP Feature Importance Across PCA Components\nPotato Leaf Disease Classification — SVM (RBF kernel)",
             fontsize=12, fontweight="bold", color="#2c3e50")
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("results/shap/shap_bar_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] Saved: results/shap/shap_bar_comparison.png")

# ── Plot 3: Heatmap ──
fig, ax = plt.subplots(figsize=(11, 4))
sns.heatmap(mean_shap_per_class, ax=ax, xticklabels=feature_names,
            yticklabels=CLASS_LABELS, cmap="YlOrRd", annot=True,
            fmt=".3f", annot_kws={"size": 9}, linewidths=0.5,
            cbar_kws={"label": "Mean |SHAP value|"})
ax.set_title("SHAP Feature Importance Heatmap — Disease Class x PCA Component\nIdentifying discriminative ResNet50 features per pathogen class",
             fontsize=12, fontweight="bold", color="#2c3e50")
ax.set_xlabel("PCA Component (ResNet50 Feature Space)", fontsize=11)
ax.set_ylabel("Disease Class", fontsize=11)
plt.tight_layout()
plt.savefig("results/shap/shap_class_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] Saved: results/shap/shap_class_heatmap.png")

# ── Summary ──
print("\n" + "=" * 60)
print("   SHAP ANALYSIS SUMMARY")
print("=" * 60)
for c, cls in enumerate(CLASS_LABELS):
    sv       = fixed_shap[c]
    mean_abs = np.abs(sv).mean(axis=0)
    top_feat = np.argsort(mean_abs)[::-1][:3]
    print(f"\n  {cls}:")
    for rank, fi in enumerate(top_feat, 1):
        print(f"    {rank}. {feature_names[fi]} (mean |SHAP| = {mean_abs[fi]:.4f})")

print("\n[OK] All SHAP results saved to results/shap/")