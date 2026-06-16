"""
classical_models.py
-------------------
Classical ML Baselines for Potato Disease Detection
Models : SVM (RBF), Random Forest, K-Nearest Neighbors
Metrics : Accuracy, Precision, Recall, F1, ROC-AUC, 95% Wilson CIs
Outputs : confusion matrices, ROC curves, comparison bar chart,
          per-class metrics CSVs, F1 heatmap, GridSearchCV results,
          KNN k-selection plot, RF feature importance, CI table/plot

FIXES APPLIED
  FIX 1  : Random seed 42 set at top
  FIX 3  : Wilson 95% confidence intervals for every model
  FIX 4  : Per-class metrics saved to CSV per model + F1 heatmap
  FIX 8  : SVM hyperparameter tuning via GridSearchCV
  FIX 9  : KNN k-selection via 5-fold CV loop
  FIX 10 : RF feature importance plot + CSV
  FIX 12 : 5-fold CV on X_train only (val set never touches CV folds)
"""

import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# FIX 1 — Reproducibility Seeds
# ─────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

os.makedirs("results/classical", exist_ok=True)
os.makedirs("results", exist_ok=True)

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# ─────────────────────────────────────────────
# 1. Load Processed Features
# ─────────────────────────────────────────────

X_train = np.load("processed/X_train_final.npy")
y_train = np.load("processed/y_train.npy").astype(int)
X_val   = np.load("processed/X_val_final.npy")
y_val   = np.load("processed/y_val.npy").astype(int)

print("=" * 65)
print("   CLASSICAL MACHINE LEARNING BASELINES")
print("=" * 65)
print(f"\nTrain : {X_train.shape} | Val : {X_val.shape}")
print(f"Classes : {CLASS_NAMES}")
print(f"\n[FIX 12] CV will run on X_train ONLY (no val leakage).")
print(f"         Note: X_train contains oversampled Healthy duplicates.")
print(f"         Val set ({len(y_val)} samples) reserved exclusively for final evaluation.")

# ─────────────────────────────────────────────
# FIX 8 — SVM Hyperparameter Tuning (GridSearchCV)
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("[FIX 8] SVM GridSearchCV — Tuning C and gamma")
print("─" * 65 + "\n")

param_grid  = {"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto"]}
cv3_strat   = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

grid_svm = GridSearchCV(
    SVC(kernel="rbf", probability=True, random_state=SEED),
    param_grid,
    cv=cv3_strat,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)
grid_svm.fit(X_train, y_train)

print(f"\nBest SVM params : {grid_svm.best_params_}")
print(f"Best 3-fold CV  : {grid_svm.best_score_:.4f}")

gs_df = pd.DataFrame(grid_svm.cv_results_)[
    ["param_C", "param_gamma", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score")
gs_df.to_csv("results/classical/svm_grid_search.csv", index=False)
print("[✓] Saved: results/classical/svm_grid_search.csv")
print(gs_df.to_string(index=False))

best_C     = grid_svm.best_params_["C"]
best_gamma = grid_svm.best_params_["gamma"]

# ─────────────────────────────────────────────
# FIX 9 — KNN k-Selection via CV Loop
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("[FIX 9] KNN k-Selection via 5-fold CV")
print("─" * 65 + "\n")

k_range  = range(1, 20, 2)   # odd k: 1, 3, 5, …, 19
k_scores = []
cv5_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for k in k_range:
    sc = cross_val_score(
        KNeighborsClassifier(n_neighbors=k, metric="euclidean", n_jobs=-1),
        X_train, y_train,
        cv=cv5_strat, scoring="accuracy"
    )
    k_scores.append(sc.mean())
    print(f"  k={k:2d}  CV Acc: {sc.mean():.4f} ± {sc.std():.4f}")

best_k = list(k_range)[int(np.argmax(k_scores))]
print(f"\nSelected k: {best_k}  (CV accuracy: {max(k_scores):.4f})")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(list(k_range), k_scores, "bo-", linewidth=2, markersize=7)
ax.axvline(x=best_k, color="red", linestyle="--", linewidth=1.8,
           label=f"Best k={best_k}  (acc={max(k_scores):.4f})")
ax.fill_between(list(k_range), k_scores, alpha=0.1, color="blue")
ax.set_xlabel("k (number of neighbours)", fontsize=12)
ax.set_ylabel("5-Fold CV Accuracy", fontsize=12)
ax.set_title("KNN: k Selection via Cross-Validation\nPotato Disease Detection — PCA Features",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(alpha=0.4)
plt.tight_layout()
plt.savefig("results/classical/knn_k_selection.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/classical/knn_k_selection.png")

# ─────────────────────────────────────────────
# 2. Define Models (with tuned hyperparameters)
# ─────────────────────────────────────────────

models = {
    "SVM (RBF)": SVC(
        kernel="rbf",
        C=best_C,
        gamma=best_gamma,
        probability=True,
        random_state=SEED
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=SEED,
        n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=best_k,
        metric="euclidean",
        n_jobs=-1
    )
}

print(f"\nFinal model params:")
print(f"  SVM  : C={best_C}, gamma='{best_gamma}' (GridSearchCV selected)")
print(f"  RF   : n_estimators=200, random_state={SEED}")
print(f"  KNN  : k={best_k} (CV selected), metric='euclidean'")

# ─────────────────────────────────────────────
# FIX 12 — Corrected 5-Fold CV (X_train only)
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("[FIX 12] 5-Fold Stratified CV — X_train ONLY (corrected)")
print("─" * 65 + "\n")

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = {}

for name, model in models.items():
    scores = cross_val_score(
        model, X_train, y_train,   # FIX 12: X_train only, NOT X_train+X_val
        cv=cv5, scoring="accuracy", n_jobs=-1
    )
    cv_results[name] = scores
    print(f"  {name:<18}  Acc: {scores.mean():.4f} ± {scores.std():.4f}")

# Save corrected CV results
cv_out = pd.DataFrame(cv_results,
                      index=[f"Fold_{i+1}" for i in range(5)])
cv_out.loc["Mean"] = cv_out.mean()
cv_out.loc["Std"]  = cv_out.std()
cv_out.to_csv("results/classical/cv_corrected_results.csv")
print("\n[✓] Saved: results/classical/cv_corrected_results.csv")

# ─────────────────────────────────────────────
# 3. Train on Full Train Set, Evaluate on Val
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("Validation Set Evaluation")
print("─" * 65 + "\n")

val_results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    acc    = accuracy_score(y_val, y_pred)
    val_results[name] = {
        "model": model,
        "y_pred": y_pred,
        "accuracy": acc
    }
    print(f"  {name:<18} Val Accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred,
                                target_names=CLASS_NAMES, digits=4))

# ─────────────────────────────────────────────
# FIX 3 — Confidence Intervals (Wilson 95% CI)
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("[FIX 3] Wilson 95% Confidence Intervals")
print("─" * 65 + "\n")

try:
    from statsmodels.stats.proportion import proportion_confint
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "statsmodels", "-q"])
    from statsmodels.stats.proportion import proportion_confint

n_val = len(y_val)
ci_rows = []

for name, res in val_results.items():
    acc       = res["accuracy"]
    n_correct = int(round(acc * n_val))
    lo, hi    = proportion_confint(n_correct, n_val, alpha=0.05, method="wilson")
    print(f"  {name:<18}  Acc={acc:.4f}  95% CI=[{lo:.4f}–{hi:.4f}]  n={n_val}")
    ci_rows.append({
        "Model"        : name,
        "Accuracy"     : round(acc, 4),
        "CI_Lower_95"  : round(lo, 4),
        "CI_Upper_95"  : round(hi, 4),
        "N_samples"    : n_val,
        "N_correct"    : n_correct,
        "Dataset"      : "Validation (431 samples)"
    })

# Add known results for ResNet50 and QSVMs
extras = [
    ("ResNet50",      0.9930, n_val,  "Validation (431 samples)"),
    ("QSVM-PauliX",  0.9000, 60,     "QSVM test subset (60 samples)"),
    ("QSVM-Z",       0.8500, 60,     "QSVM test subset (60 samples)"),
    ("QSVM-ZZ",      0.5333, 60,     "QSVM test subset (60 samples)"),
]
for mname, macc, mn, mdataset in extras:
    nc     = int(round(macc * mn))
    lo, hi = proportion_confint(nc, mn, alpha=0.05, method="wilson")
    ci_rows.append({
        "Model"       : mname,
        "Accuracy"    : macc,
        "CI_Lower_95" : round(lo, 4),
        "CI_Upper_95" : round(hi, 4),
        "N_samples"   : mn,
        "N_correct"   : nc,
        "Dataset"     : mdataset
    })
    print(f"  {mname:<18}  Acc={macc:.4f}  95% CI=[{lo:.4f}–{hi:.4f}]  n={mn}")

ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv("results/confidence_intervals_table.csv", index=False)
print("\n[✓] Saved: results/confidence_intervals_table.csv")
print("\n" + ci_df.to_string(index=False))

# CI Plot with error bars
ordered_names = (
    list(val_results.keys()) +
    ["ResNet50", "QSVM-PauliX", "QSVM-Z", "QSVM-ZZ"]
)
ci_plot_df = ci_df[ci_df["Model"].isin(ordered_names)].set_index("Model").loc[ordered_names]

err_lo  = (ci_plot_df["Accuracy"] - ci_plot_df["CI_Lower_95"]).tolist()
err_hi  = (ci_plot_df["CI_Upper_95"] - ci_plot_df["Accuracy"]).tolist()
accs_ci = ci_plot_df["Accuracy"].tolist()
clrs_ci = ["#4C72B0","#DD8452","#55A868",
           "#2c3e50","#27ae60","#f39c12","#e74c3c"]

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.bar(ordered_names, [a * 100 for a in accs_ci],
              color=clrs_ci, edgecolor="black", linewidth=0.8, alpha=0.88,
              yerr=[[e * 100 for e in err_lo], [e * 100 for e in err_hi]],
              capsize=7, error_kw={"linewidth": 2, "color": "#333"})

for bar, acc, lo, hi in zip(bars, accs_ci,
                             ci_plot_df["CI_Lower_95"], ci_plot_df["CI_Upper_95"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(err_hi) * 100 + 1.0,
            f"{acc*100:.1f}%\n[{lo*100:.1f}–{hi*100:.1f}]",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax.axvline(x=2.5, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)
ax.text(2.52, 108, "← Classical   |   Deep / Quantum →",
        fontsize=9, color="gray")
ax.set_title(
    "Model Accuracy with 95% Wilson Confidence Intervals\n"
    "Potato Disease Detection — All Models",
    fontsize=13, fontweight="bold"
)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_xlabel("Model", fontsize=12)
ax.set_ylim(0, 118)
ax.tick_params(axis="x", labelsize=9, rotation=15)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("results/confidence_intervals_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/confidence_intervals_plot.png")

# ─────────────────────────────────────────────
# FIX 4 — Per-Class Metrics Saved to CSV + F1 Heatmap
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("[FIX 4] Per-Class Metrics Saved to CSV")
print("─" * 65 + "\n")

f1_heatmap_data = {}

for name, res in val_results.items():
    report  = classification_report(
        y_val, res["y_pred"],
        target_names=CLASS_NAMES,
        output_dict=True
    )
    df_rep  = pd.DataFrame(report).transpose()
    safe    = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    out_path = f"results/per_class_metrics_{safe}.csv"
    df_rep.to_csv(out_path)
    print(f"  [✓] {out_path}")
    print(df_rep.to_string())
    print()
    f1_heatmap_data[name] = {cls: report[cls]["f1-score"] for cls in CLASS_NAMES}

# Per-class F1 heatmap (models × classes)
f1_df = pd.DataFrame(f1_heatmap_data).T
fig, ax = plt.subplots(figsize=(9, 4))
sns.heatmap(f1_df, annot=True, fmt=".3f", cmap="YlGnBu",
            linewidths=0.6, ax=ax, vmin=0, vmax=1,
            cbar_kws={"label": "F1-Score"},
            annot_kws={"size": 12, "weight": "bold"})
ax.set_title(
    "Per-Class F1-Score Heatmap — Classical Models\n"
    "Potato Disease Detection (Early Blight / Late Blight / Healthy)",
    fontsize=12, fontweight="bold"
)
ax.set_xlabel("Disease Class", fontsize=11)
ax.set_ylabel("Model", fontsize=11)
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig("results/per_class_f1_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/per_class_f1_heatmap.png")

# ─────────────────────────────────────────────
# 4. Confusion Matrices
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices — Classical Models",
             fontsize=15, fontweight="bold")

for ax, (name, res) in zip(axes, val_results.items()):
    cm = confusion_matrix(y_val, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, linecolor="gray",
                ax=ax, annot_kws={"size": 13})
    ax.set_title(f"{name}\nAcc: {res['accuracy']:.4f}",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, rotation=0, fontsize=9)

plt.tight_layout()
plt.savefig("results/classical/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[✓] Saved: results/classical/confusion_matrices.png")

# ─────────────────────────────────────────────
# 5. ROC Curves (One-vs-Rest, multiclass)
# ─────────────────────────────────────────────

y_val_bin  = label_binarize(y_val, classes=[0, 1, 2])
colors_roc = ["#e74c3c", "#3498db", "#2ecc71"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("ROC Curves — Classical Models (One-vs-Rest)",
             fontsize=15, fontweight="bold")

for ax, (name, res) in zip(axes, val_results.items()):
    y_prob = res["model"].predict_proba(X_val)
    for i, (cls, color) in enumerate(zip(CLASS_NAMES, colors_roc)):
        fpr, tpr, _ = roc_curve(y_val_bin[:, i], y_prob[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{cls} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_title(f"{name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/classical/roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/classical/roc_curves.png")

# ─────────────────────────────────────────────
# FIX 10 — Random Forest Feature Importance
# ─────────────────────────────────────────────

print("\n" + "─" * 65)
print("[FIX 10] Random Forest Feature Importance")
print("─" * 65 + "\n")

rf_model    = val_results["Random Forest"]["model"]
importances = rf_model.feature_importances_
n_feats     = len(importances)
pca_labels  = [f"PC{i+1}" for i in range(n_feats)]
sorted_idx  = np.argsort(importances)[::-1]

for rank, idx in enumerate(sorted_idx):
    print(f"  {rank+1}. {pca_labels[idx]}  importance={importances[idx]*100:.2f}%")

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(n_feats),
       importances[sorted_idx] * 100,
       color="steelblue", edgecolor="white", linewidth=0.8, alpha=0.9)
for i, (importance, idx) in enumerate(zip(importances[sorted_idx], sorted_idx)):
    ax.text(i, importance * 100 + 0.2, f"{importance*100:.1f}%",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(range(n_feats))
ax.set_xticklabels([pca_labels[i] for i in sorted_idx], fontsize=11)
ax.set_xlabel("PCA Component (sorted by importance)", fontsize=12)
ax.set_ylabel("Feature Importance (%)", fontsize=12)
ax.set_title(
    "Random Forest Feature Importance (PCA Components)\n"
    "Potato Disease Detection — ResNet50 + PCA Features",
    fontsize=13, fontweight="bold"
)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("results/classical/rf_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/classical/rf_feature_importance.png")

importance_df = pd.DataFrame({
    "Component": pca_labels,
    "RF_Importance": importances,
    "RF_Importance_pct": importances * 100
}).sort_values("RF_Importance", ascending=False)
importance_df.to_csv("results/classical/rf_feature_importance.csv", index=False)
print("[✓] Saved: results/classical/rf_feature_importance.csv")

# ─────────────────────────────────────────────
# 6. Model Comparison Bar Chart (CV vs Val)
# ─────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 6))
model_names_l = list(cv_results.keys())
cv_means      = [cv_results[n].mean() * 100 for n in model_names_l]
cv_stds       = [cv_results[n].std()  * 100 for n in model_names_l]
val_accs_pct  = [val_results[n]["accuracy"] * 100 for n in model_names_l]
x     = np.arange(len(model_names_l))
width = 0.35

bars1 = ax.bar(x - width / 2, cv_means, width,
               label="5-Fold CV Accuracy (corrected: X_train only)",
               color="#4C72B0", edgecolor="black", linewidth=0.8,
               yerr=cv_stds, capsize=5, alpha=0.9)
bars2 = ax.bar(x + width / 2, val_accs_pct, width,
               label="Validation Accuracy",
               color="#DD8452", edgecolor="black", linewidth=0.8, alpha=0.9)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.2f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.2f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_title(
    "Classical Model Comparison\nCV (corrected: X_train only) vs Validation Accuracy",
    fontsize=14, fontweight="bold"
)
ax.set_xlabel("Model", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(model_names_l, fontsize=11)
ax.set_ylim(60, 115)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("results/classical/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/classical/model_comparison.png")

# ─────────────────────────────────────────────
# 7. Final Summary
# ─────────────────────────────────────────────

print("\n" + "=" * 65)
print("   CLASSICAL MODELS SUMMARY — ALL FIXES APPLIED")
print("=" * 65)
print(f"\n{'Model':<20} {'CV Acc':<14} {'Val Acc':<12} {'95% CI (val)'}")
print("-" * 65)

for row in ci_df[ci_df["Model"].isin(model_names_l)].itertuples():
    cv_arr = cv_results.get(row.Model)
    cv_str = f"{cv_arr.mean():.4f}±{cv_arr.std():.4f}" if cv_arr is not None else "N/A"
    print(f"{row.Model:<20} {cv_str:<14} {row.Accuracy:<12.4f} [{row.CI_Lower_95:.4f}–{row.CI_Upper_95:.4f}]")

best_model = max(val_results, key=lambda n: val_results[n]["accuracy"])
print(f"\n  Best classical model : {best_model} ({val_results[best_model]['accuracy']:.4f})")
print(f"  SVM hyperparams     : C={best_C}, gamma='{best_gamma}' (GridSearchCV)")
print(f"  KNN optimal k       : {best_k} (CV loop selected)")
print("=" * 65)
print("\n[✓] All classical results saved.")
print("    New files added:")
print("    results/classical/svm_grid_search.csv")
print("    results/classical/knn_k_selection.png")
print("    results/classical/cv_corrected_results.csv")
print("    results/classical/rf_feature_importance.png")
print("    results/classical/rf_feature_importance.csv")
print("    results/confidence_intervals_table.csv")
print("    results/confidence_intervals_plot.png")
print("    results/per_class_metrics_*.csv (3 files)")
print("    results/per_class_f1_heatmap.png")