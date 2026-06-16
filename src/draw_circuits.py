"""
draw_circuits.py
----------------
Saves quantum circuit diagrams to results/quantum/
FIX 1: Random seeds added
"""

# FIX 1: Reproducibility seeds
import random
import numpy as np
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap, PauliFeatureMap

os.makedirs("results/quantum", exist_ok=True)

maps = {
    "z_feature_map":      ZFeatureMap(feature_dimension=9, reps=2),
    "zz_feature_map":     ZZFeatureMap(feature_dimension=9, reps=2),
    "paulix_feature_map": PauliFeatureMap(feature_dimension=9, paulis=["X"], reps=2)
}

for name, fm in maps.items():
    fig = fm.decompose().draw(output="mpl", fold=-1)
    save_path = f"results/quantum/circuit_{name}.png"
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {save_path}")

print("\nAll circuit diagrams saved successfully.")