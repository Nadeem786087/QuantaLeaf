"""
fair_comparison_qsvm.py
-----------------------
FIX 2 — Scientifically Fair Classical vs QSVM Comparison
=========================================================

PROBLEM: In the original study, classical models (SVM/RF/KNN) were
trained on 2400 samples but QSVM was trained on only 150 samples.
This is scientifically invalid — you cannot compare accuracies
across different sample sizes.

FIX: Re-train SVM, Random Forest, and KNN on the IDENTICAL 150-sample
training subset and IDENTICAL 60-sample test subset used for QSVM.
QSVM results are loaded from the original experiment (no re-simulation).

Outputs:
  results/quantum/fair_comparison_150samples.csv
  results/quantum/fair_comparison_chart.png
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
import pandas as pd
from collections import Counter

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, classification_report
from statsmodels.stats.proportion import proportion_confint
import warnings
warnings.filterwarnings("ignore")

os.makedirs("results/quantum", exist_ok=True)

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# ─────────────────────────────────────────────
# 1. Load Processed Features
# ─────────────────────────────────────────────

X_train_full = np.load("processed/X_train_final.npy")
y_train_full = np.load("processed/y_train.npy").astype(int)
X_val_full   = np.load("processed/X_val_final.npy")
y_val_full   = np.load("processed/y_val.npy").astype(int)

n_qubits = int(np.load("processed/n_components.npy")[0])
n_qubits = min(n_qubits, 9)
X_train_q = X_train_full[:, :n_qubits]
X_val_q   = X_val_full[:, :n_qubits]

print("=" * 65)
print("   FIX 2: FAIR COMPARISON — SAME 150/60 SAMPLE SUBSET")
print("=" * 65)
print(f"\nn_features: {n_qubits} (same as QSVM qubit count)")

# ─────────────────────────────────────────────
# 2. Re-create IDENTICAL 150/60 split used by QSVM
#    Using SAME random_state=42 as quantum_models.py
# ─────────────────────────────────────────────

X_all_q = np.vstack([X_train_q, X_val_q])
y_all   = np.concatenate([y_train_full, y_val_full])

TRAIN_SIZE = 150
TEST_SIZE  = 60

sss = StratifiedShuffleSplit(
    n_splits=1, test_size=TEST_SIZE,
    train_size=TRAIN_SIZE, random_state=SEED
)
idx_train, idx_test = next(sss.split(X_all_q, y_all))

X_sub_train = X_all_q[idx_train]
y_sub_train = y_all[idx_train]
X_sub_test  = X_all_q[idx_test]
y_sub_test  = y_all[idx_test]

print(f"\nSubset split (same as QSVM experiment):")
print(f"  Train: {X_sub_train.shape}  Classes: {dict(Counter(y_sub_train))}")
print(f"  Test:  {X_sub_test.shape}   Classes: {dict(Counter(y_sub_test))}")

# ─────────────────────────────────────────────
# 3. Train Classical Models on 150-Sample Subset
# ─────────────────────────────────────────────

print("\n── Training classical models on 150-sample subset ──\n")

classical_models = {
    "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale",
                      probability=True, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200,
                                             random_state=SEED, n_jobs=-1),
    "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, metric="euclidean",
                                       n_jobs=-1),
}

fair_results = {}

for name, clf in classical_models.items():
    clf.fit(X_sub_train, y_sub_train)
    y_pred = clf.predict(X_sub_test)
    acc    = accuracy_score(y_sub_test, y_pred)
    fair_results[name] = {
        "y_pred"  : y_pred,
        "accuracy": acc
    }
    print(f"  {name:<20}  Acc: {acc:.4f}")
    print(classification_report(
        y_sub_test, y_pred,
        target_names=CLASS_NAMES, digits=4
    ))

# ─────────────────────────────────────────────
# 4. Known QSVM Results (from original experiment)
#    These were obtained with same 150/60 split
# ─────────────────────────────────────────────

qsvm_results = {
    "QSVM-Z":      0.8500,
    "QSVM-ZZ":     0.5333,
    "QSVM-PauliX": 0.9000,
}

# ─────────────────────────────────────────────
# 5. Build Fair Comparison DataFrame with CIs
# ─────────────────────────────────────────────

print("\n── Fair Comparison Results (all on 60 test samples) ──\n")

rows = []
n_test = TEST_SIZE

for name, res in fair_results.items():
    acc    = res["accuracy"]
    nc     = int(round(acc * n_test))
    lo, hi = proportion_confint(nc, n_test, alpha=0.05, method="wilson")
    rows.append({
        "Model"      : name,
        "Type"       : "Classical",
        "Accuracy"   : round(acc, 4),
        "CI_Lower"   : round(lo, 4),
        "CI_Upper"   : round(hi, 4),
        "N_train"    : TRAIN_SIZE,
        "N_test"     : n_test
    })
    print(f"  {name:<22} Acc={acc:.4f}  CI=[{lo:.4f}–{hi:.4f}]  n={n_test}")

for name, acc in qsvm_results.items():
    nc     = int(round(acc * n_test))
    lo, hi = proportion_confint(nc, n_test, alpha=0.05, method="wilson")
    rows.append({
        "Model"      : name,
        "Type"       : "Quantum",
        "Accuracy"   : round(acc, 4),
        "CI_Lower"   : round(lo, 4),
        "CI_Upper"   : round(hi, 4),
        "N_train"    : TRAIN_SIZE,
        "N_test"     : n_test
    })
    print(f"  {name:<22} Acc={acc:.4f}  CI=[{lo:.4f}–{hi:.4f}]  n={n_test}")

df_fair = pd.DataFrame(rows)
df_fair.to_csv("results/quantum/fair_comparison_150samples.csv", index=False)
print("\n[✓] Saved: results/quantum/fair_comparison_150samples.csv")
print("\n" + df_fair.to_string(index=False))

# ─────────────────────────────────────────────
# 6. Fair Comparison Bar Chart
# ─────────────────────────────────────────────

model_order = [
    "SVM (RBF)", "Random Forest", "KNN (k=7)",
    "QSVM-Z", "QSVM-ZZ", "QSVM-PauliX"
]

df_plot = df_fair.set_index("Model").loc[model_order]
accs    = df_plot["Accuracy"].tolist()
err_lo  = (df_plot["Accuracy"] - df_plot["CI_Lower"]).tolist()
err_hi  = (df_plot["CI_Upper"] - df_plot["Accuracy"]).tolist()
colors  = ["#2980b9","#2980b9","#2980b9","#8e44ad","#8e44ad","#8e44ad"]

fig, ax = plt.subplots(figsize=(13, 7))

bars = ax.bar(model_order,
              [a * 100 for a in accs],
              color=colors, edgecolor="black", linewidth=0.9,
              alpha=0.88, width=0.55,
              yerr=[[e * 100 for e in err_lo], [e * 100 for e in err_hi]],
              capsize=8, error_kw={"linewidth": 2, "color": "#333"})

for bar, acc, lo, hi in zip(bars, accs, df_plot["CI_Lower"], df_plot["CI_Upper"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(err_hi) * 100 + 1.0,
            f"{acc*100:.1f}%\n[{lo*100:.1f}–{hi*100:.1f}]",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# Divider between classical and quantum
ax.axvline(x=2.5, color="gray", linestyle="--", linewidth=1.8, alpha=0.7)
ax.text(2.52, 105, "← Classical  |  Quantum →",
        fontsize=10, color="gray", va="top")

import matplotlib.patches as mpatches
classical_patch = mpatches.Patch(color="#2980b9", label="Classical Models")
quantum_patch   = mpatches.Patch(color="#8e44ad", label="Quantum Models (QSVM)")
ax.legend(handles=[classical_patch, quantum_patch], fontsize=11, loc="lower right")

ax.set_title(
    "Fair Comparison: Classical vs Quantum ML\n"
    "IDENTICAL training set (n=150) and test set (n=60) for ALL models\n"
    "With 95% Wilson Confidence Intervals",
    fontsize=13, fontweight="bold"
)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_xlabel("Model", fontsize=12)
ax.set_ylim(0, 120)
ax.set_xticklabels(model_order, fontsize=10)
ax.grid(axis="y", alpha=0.35)

# Annotation box
ax.text(0.01, 0.98,
        f"All models: train n={TRAIN_SIZE}, test n={TEST_SIZE}\n"
        f"Features: {n_qubits} PCA components (same as QSVM)\n"
        "This comparison is scientifically fair.",
        transform=ax.transAxes,
        fontsize=9, va="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffbeb",
                  alpha=0.9, edgecolor="#fde68a"))

plt.tight_layout()
plt.savefig("results/quantum/fair_comparison_chart.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/quantum/fair_comparison_chart.png")

# ─────────────────────────────────────────────
# 7. Summary
# ─────────────────────────────────────────────

print("\n" + "=" * 65)
print("   FIX 2: FAIR COMPARISON SUMMARY")
print("=" * 65)
print(f"\n{'Model':<22} {'Type':<12} {'Accuracy':<12} {'95% CI'}")
print("-" * 65)
for row in df_fair.itertuples():
    print(f"{row.Model:<22} {row.Type:<12} {row.Accuracy:<12.4f} "
          f"[{row.CI_Lower:.4f}–{row.CI_Upper:.4f}]")

# Find best in each category
classical_rows = df_fair[df_fair["Type"] == "Classical"]
quantum_rows   = df_fair[df_fair["Type"] == "Quantum"]
best_cl = classical_rows.loc[classical_rows["Accuracy"].idxmax()]
best_qt = quantum_rows.loc[quantum_rows["Accuracy"].idxmax()]

print(f"\n  Best classical (n=150): {best_cl['Model']} ({best_cl['Accuracy']:.4f})")
print(f"  Best quantum  (n=150): {best_qt['Model']}  ({best_qt['Accuracy']:.4f})")
gap = (best_qt["Accuracy"] - best_cl["Accuracy"]) * 100
print(f"  Accuracy gap (quantum - best classical): {gap:+.2f}%")
print("=" * 65)
print("\n[✓] All fair comparison results saved to results/quantum/")
