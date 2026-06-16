"""
quantum_models.py
-----------------
Quantum Support Vector Machine for Potato Disease Detection
FIX 1: Random seeds added
FIX 4: Per-class metrics saved to CSV per kernel
"""

# FIX 1: Reproducibility seeds
import random
SEED = 42
random.seed(SEED)

import os
import time
import numpy as np
np.random.seed(SEED)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import StratifiedShuffleSplit

import warnings
warnings.filterwarnings("ignore")

# Qiskit imports
from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap, PauliFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

os.makedirs("results/quantum", exist_ok=True)

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# ─────────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────────

X_train_full = np.load("processed/X_train_final.npy")
y_train_full = np.load("processed/y_train.npy").astype(int)
X_val_full   = np.load("processed/X_val_final.npy")
y_val_full   = np.load("processed/y_val.npy").astype(int)

# Auto-read n_qubits from PCA step
n_qubits = int(np.load("processed/n_components.npy")[0])

# For quantum feasibility on CPU, cap at 9 qubits
# (each extra qubit squares the simulation cost)
n_qubits = min(n_qubits, 9)
X_train_q = X_train_full[:, :n_qubits]
X_val_q   = X_val_full[:, :n_qubits]

print("=" * 55)
print("   QUANTUM SVM PIPELINE")
print("=" * 55)
print(f"\nn_qubits (feature dimensions) : {n_qubits}")


# ─────────────────────────────────────────────
# 2. Stratified Sample for CPU Feasibility
#    Train: 150 samples | Test: 60 samples
# ─────────────────────────────────────────────

X_all_q = np.vstack([X_train_q, X_val_q])
y_all   = np.concatenate([y_train_full, y_val_full])

TRAIN_SIZE = 150   # increase if you have time; 150 gives good results
TEST_SIZE  = 60

sss_train = StratifiedShuffleSplit(
    n_splits=1, test_size=TEST_SIZE,
    train_size=TRAIN_SIZE, random_state=42
)
idx_train, idx_test = next(sss_train.split(X_all_q, y_all))

X_qsvm_train = X_all_q[idx_train]
y_qsvm_train = y_all[idx_train]
X_qsvm_test  = X_all_q[idx_test]
y_qsvm_test  = y_all[idx_test]

print(f"\nQSVM Train : {X_qsvm_train.shape}  "
      f"Classes: {dict(Counter(y_qsvm_train))}")
print(f"QSVM Test  : {X_qsvm_test.shape}   "
      f"Classes: {dict(Counter(y_qsvm_test))}")


# ─────────────────────────────────────────────
# 3. Define Quantum Feature Maps & Kernels
# ─────────────────────────────────────────────

feature_maps = {
    "Z Feature Map": ZFeatureMap(
        feature_dimension=n_qubits, reps=2
    ),
    "ZZ Feature Map": ZZFeatureMap(
        feature_dimension=n_qubits, reps=2
    ),
    "PauliX Feature Map": PauliFeatureMap(
        feature_dimension=n_qubits, paulis=["X"], reps=2
    )
}

kernels = {
    name: FidelityQuantumKernel(feature_map=fm)
    for name, fm in feature_maps.items()
}

print("\n[✓] Quantum kernels initialized")


# ─────────────────────────────────────────────
# 4. Save Quantum Circuit Diagrams
# ─────────────────────────────────────────────

print("\n── Saving Quantum Circuit Diagrams ──")

for name, fm in feature_maps.items():
    try:
        circuit = fm.decompose()
        fig = circuit.draw(output="mpl", fold=-1)
        safe_name = name.lower().replace(" ", "_")
        fig.savefig(
            f"results/quantum/circuit_{safe_name}.png",
            dpi=120, bbox_inches="tight"
        )
        plt.close(fig)
        print(f"  [✓] Saved circuit: circuit_{safe_name}.png")
    except Exception as e:
        print(f"  [!] Circuit draw skipped for {name}: {e}")


# ─────────────────────────────────────────────
# 5. Train & Evaluate Each QSVM
# ─────────────────────────────────────────────

print("\n── Training Quantum SVMs ──\n")

qsvm_results = {}

for name, kernel in kernels.items():
    print(f"  Training {name}...")
    t0 = time.time()

    qsvc = QSVC(quantum_kernel=kernel)
    qsvc.fit(X_qsvm_train, y_qsvm_train)

    y_pred = qsvc.predict(X_qsvm_test)
    acc    = accuracy_score(y_qsvm_test, y_pred)
    elapsed = time.time() - t0

    qsvm_results[name] = {
        "model": qsvc,
        "y_pred": y_pred,
        "accuracy": acc,
        "time": elapsed
    }

    print(f"    Accuracy : {acc:.4f}   Time : {elapsed:.1f}s")


# ─────────────────────────────────────────────
# 6. Classification Reports + FIX 4: Save to CSV
# ─────────────────────────────────────────────

print("\n── Classification Reports (FIX 4: saved to CSV) ──\n")

try:
    import pandas as pd
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas", "-q"])
    import pandas as pd

for name, res in qsvm_results.items():
    print(f"── {name} ──")
    report = classification_report(
        y_qsvm_test, res["y_pred"],
        target_names=CLASS_NAMES, digits=4,
        output_dict=False
    )
    print(report)
    # FIX 4: Save per-class metrics to CSV
    report_dict = classification_report(
        y_qsvm_test, res["y_pred"],
        target_names=CLASS_NAMES, digits=4,
        output_dict=True
    )
    safe = name.lower().replace(" ", "_")
    df_rep = pd.DataFrame(report_dict).transpose()
    df_rep.to_csv(f"results/per_class_metrics_qsvm_{safe}.csv")
    print(f"  [✓] Saved: results/per_class_metrics_qsvm_{safe}.csv")


# ─────────────────────────────────────────────
# 7. Confusion Matrices
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices — Quantum SVM Kernels",
             fontsize=15, fontweight="bold")

for ax, (name, res) in zip(axes, qsvm_results.items()):
    cm = confusion_matrix(y_qsvm_test, res["y_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Purples",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5, linecolor="gray",
        ax=ax, annot_kws={"size": 13}
    )
    ax.set_title(f"{name}\nAcc: {res['accuracy']:.4f}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, rotation=0, fontsize=9)

plt.tight_layout()
plt.savefig("results/quantum/confusion_matrices_qsvm.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("\n[✓] Saved: results/quantum/confusion_matrices_qsvm.png")


# ─────────────────────────────────────────────
# 8. Kernel Comparison Bar Chart
# ─────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 6))

kernel_names = list(qsvm_results.keys())
accuracies   = [qsvm_results[n]["accuracy"] * 100 for n in kernel_names]
times        = [qsvm_results[n]["time"] for n in kernel_names]

colors = ["#8e44ad", "#2980b9", "#16a085"]
bars = ax.bar(kernel_names, accuracies,
              color=colors, edgecolor="black",
              linewidth=0.8, alpha=0.9, width=0.5)

for bar, t in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.4,
            f"{bar.get_height():.2f}%\n({t:.0f}s)",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold")

ax.set_title("Quantum SVM Kernel Comparison\n(Accuracy on Test Subset)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Quantum Kernel", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, 110)
ax.grid(axis="y", alpha=0.4)
ax.set_xticklabels(kernel_names, fontsize=10)

plt.tight_layout()
plt.savefig("results/quantum/kernel_comparison.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/quantum/kernel_comparison.png")


# ─────────────────────────────────────────────
# 9. Summary
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("   QUANTUM SVM SUMMARY")
print("=" * 55)
print(f"{'Kernel':<25} {'Accuracy':>10} {'Time(s)':>10}")
print("-" * 47)
for name, res in qsvm_results.items():
    print(f"{name:<25} {res['accuracy']:>10.4f} {res['time']:>10.1f}")

best = max(qsvm_results, key=lambda n: qsvm_results[n]["accuracy"])
print(f"\n  Best Kernel : {best} "
      f"({qsvm_results[best]['accuracy']:.4f} accuracy)")
print("=" * 55)
print("\n[✓] All quantum results saved to results/quantum/")