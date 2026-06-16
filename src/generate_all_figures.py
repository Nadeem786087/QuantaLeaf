"""
generate_all_figures.py
-----------------------
STEP 3 — Master Figure Generation Script
Runs all analysis scripts in dependency order and verifies all outputs.

Usage:
    python src/generate_all_figures.py

Pipeline order:
    1. pca_features.py          (FIX 6, 11)
    2. classical_models.py      (FIX 1, 3, 4, 8, 9, 10, 12)
    3. fair_comparison_qsvm.py  (FIX 2)
    4. shap_analysis.py         (FIX 1)
    5. gradcam.py               (FIX 1)
    [quantum_models.py and kta_analysis.py are skipped — >30 min; use saved results]
"""

import os
import sys
import time
import subprocess

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

PYTHON = sys.executable

SCRIPTS = [
    ("FIX 6/11 — PCA Features + Loadings",    "src/pca_features.py",         600),
    ("FIX 1/3/4/8/9/10/12 — Classical Models","src/classical_models.py",     900),
    ("FIX 2 — Fair QSVM Comparison",          "src/fair_comparison_qsvm.py", 120),
    ("FIX 1 — SHAP Analysis",                 "src/shap_analysis.py",        300),
    ("FIX 1 — Grad-CAM Heatmaps",             "src/gradcam.py",              300),
]

EXPECTED_OUTPUTS = [
    # PCA
    "results/pca_variance_analysis.png",
    "results/pca_variance_explained.png",
    "results/shap/pca_loadings_full.csv",
    "results/shap/pca_loadings_heatmap.png",
    "processed/X_train_final.npy",
    "processed/X_val_final.npy",
    "processed/n_components.npy",
    # Classical
    "results/classical/confusion_matrices.png",
    "results/classical/roc_curves.png",
    "results/classical/model_comparison.png",
    "results/classical/svm_grid_search.csv",
    "results/classical/knn_k_selection.png",
    "results/classical/cv_corrected_results.csv",
    "results/classical/rf_feature_importance.png",
    "results/classical/rf_feature_importance.csv",
    "results/confidence_intervals_table.csv",
    "results/confidence_intervals_plot.png",
    "results/per_class_f1_heatmap.png",
    # Fair comparison
    "results/quantum/fair_comparison_150samples.csv",
    "results/quantum/fair_comparison_chart.png",
    # SHAP
    "results/shap/shap_summary_beeswarm.png",
    "results/shap/shap_bar_comparison.png",
    "results/shap/shap_class_heatmap.png",
    # GradCAM
    "results/gradcam/gradcam_grid.png",
    "results/gradcam/gradcam_intensity_analysis.png",
    # Training (pre-existing)
    "results/training/training_curves.png",
    "results/training/training_history.json",
    "results/training/confusion_matrix_resnet.png",
    # Quantum (pre-existing)
    "results/quantum/confusion_matrices_qsvm.png",
    "results/quantum/kernel_comparison.png",
    # KTA (pre-existing)
    "results/kta/kernel_matrices.png",
    "results/kta/kta_vs_accuracy.png",
    "results/kta/kta_summary_table.png",
    "results/kta/kta_correlation_stats.txt",
]

# ─────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────

def run_script(label, script, timeout):
    print(f"\n{'='*65}")
    print(f"  RUNNING: {label}")
    print(f"  Script : {script}")
    print(f"{'='*65}\n")
    t0 = time.time()

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [PYTHON, script],
        capture_output=False,
        timeout=timeout,
        env=env
    )

    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"\n  [OK] Completed in {elapsed:.0f}s")
        return True
    else:
        print(f"\n  [FAIL] Script failed (exit code {result.returncode})")
        return False


def verify_outputs():
    print(f"\n{'='*65}")
    print("  OUTPUT VERIFICATION")
    print(f"{'='*65}\n")
    all_ok = True
    for path in EXPECTED_OUTPUTS:
        exists = os.path.isfile(path)
        status = "[OK]    " if exists else "[MISSING]"
        size   = f"  ({os.path.getsize(path):,} bytes)" if exists else ""
        print(f"  {status} {path}{size}")
        if not exists:
            all_ok = False
    return all_ok


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  POTATO QML PROJECT — MASTER FIGURE GENERATION PIPELINE")
    print("  All Fixes Applied (FIX 1–12)")
    print("=" * 65)
    print(f"\nRunning {len(SCRIPTS)} scripts in dependency order...\n")

    passed = 0
    failed = []

    for label, script, timeout in SCRIPTS:
        ok = run_script(label, script, timeout)
        if ok:
            passed += 1
        else:
            failed.append(script)

    print(f"\n{'='*65}")
    print(f"  PIPELINE COMPLETE: {passed}/{len(SCRIPTS)} scripts passed")
    if failed:
        print(f"  FAILED: {failed}")
    print(f"{'='*65}")

    all_outputs_ok = verify_outputs()

    if all_outputs_ok and not failed:
        print("\n  ALL OUTPUTS VERIFIED. Pipeline is complete.")
        sys.exit(0)
    else:
        print("\n  SOME OUTPUTS ARE MISSING. Check logs above.")
        sys.exit(1)
