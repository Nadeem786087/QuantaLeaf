# 🌿 QuantaLeaf
### A Quantum-Classical Hybrid Framework for Interpretable Potato Leaf Disease Diagnosis

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Qiskit-1.0.2-6929C4?logo=ibm&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.58-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/ResNet50-99.30%25-16a34a" />
  <img src="https://img.shields.io/badge/QSVM_PauliX-90.00%25-7c3aed" />
  <img src="https://img.shields.io/badge/KTA_r-0.996-0f766e" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

<p align="center">
  <strong>Muhammad Nadeem</strong> · 2022-GCUF-04131<br>
  BS Bioinformatics Final Year Project · GC University Faisalabad<br>
  Supervisor: Dr. Muhammad Shahid · June 2026
</p>

---

## Overview

QuantaLeaf is a research-grade quantum-classical hybrid machine learning system for automated, interpretable diagnosis of potato leaf diseases. It addresses three simultaneous challenges in agricultural AI:

1. **Speed** — *Phytophthora infestans* can destroy an entire field in 5–7 days. Diagnosis must be instant.
2. **Scale** — Expert agronomists are absent from most rural communities in Pakistan and South Asia.
3. **Opacity** — Existing CNNs achieve >99% accuracy but give no interpretable biological justification — creating a trust barrier for pathologists, agronomists, and regulators.

QuantaLeaf combines ResNet50 deep feature extraction, classical and quantum SVMs, Kernel Target Alignment (KTA) analysis, and a dual-level XAI framework (Grad-CAM + SHAP) into a single research platform.

---

## Key Results

| Model | Accuracy | 95% CI | Training n |
|-------|----------|--------|-----------|
| ResNet50 (fine-tuned) | **99.30%** | [97.97–99.76%] | 2,400 |
| SVM RBF | 93.97% | [91.31–95.85%] | 1,721 |
| Random Forest | 91.88% | [88.92–94.10%] | 1,721 |
| KNN (k=7) | 88.86% | [85.54–91.50%] | 1,721 |
| **QSVM PauliX** | **90.00%** | [79.85–95.34%] | 150 |
| QSVM Z | 85.00% | [73.89–91.90%] | 150 |
| QSVM ZZ | 53.33% | [40.89–65.37%] | 150 |

| Contribution | Finding |
|---|---|
| KTA–accuracy correlation | **r = 0.996** (Pearson, n=3 kernels) |
| ZZFeatureMap collapse | Off-diagonal σ = **0.0037** (barren plateau) |
| Z / PauliX off-diagonal σ | 0.1906 / 0.2348 (well-conditioned) |
| PC2 SHAP (Late Blight) | **0.342** — universal disease discriminator |

---

## Novel Contributions

**C1 — KTA as Training-Free Kernel Selector**
Kernel Target Alignment achieves r = 0.996 correlation with QSVM classification accuracy across three quantum feature maps — computed without training a single model. First demonstration in plant pathology. Reduces kernel selection cost from 1,440 seconds (ZZFeatureMap training) to seconds.

**C2 — Barren Plateau Identification in Agricultural QML**
ZZFeatureMap off-diagonal σ = 0.0037 provides the first quantified evidence of quantum kernel concentration collapse in agricultural image classification. Two-qubit ZZ entanglement maps all sample pairs to indistinguishable quantum states, eliminating class-discriminative structure.

**C3 — Quantum Data-Efficiency Evidence**
QSVM PauliX achieves 90.00% accuracy on 150 training samples, exceeding classical KNN trained on 2,400 samples (89.10%). Preliminary evidence of quantum data efficiency in limited-sample agricultural tasks.

**C4 — Dual-XAI: Grad-CAM + SHAP**
First combined spatial (Grad-CAM) and feature-level (SHAP) explainability framework for a quantum-classical plant disease system. PC2 identified as universal disease discriminator across all three classes (encoding chromatic contrast between healthy green and necrotic tissue). Novel CAM Activation Intensity metric introduced.

---

## Pipeline

```
Image Input (2,152 leaf images)
    │
    ▼
ResNet50 Feature Extraction
(ImageNet weights · frozen backbone · 2,048-dim vectors)
    │
    ▼
PCA → 9 Components (22.01% variance · matches 9-qubit circuit)
StandardScaler + MinMax [-1, 1]
    │
    ├──────────────────────────────────────┐
    ▼                                      ▼
Classical ML                         Quantum ML
SVM / RF / KNN                  Z · ZZ · PauliX QSVM
(on 9D PCA features)            (9-qubit statevector sim)
    │                                      │
    └──────────────┬───────────────────────┘
                   ▼
         KTA Analysis + Dual XAI
         (Grad-CAM · SHAP · CAM Intensity)
```

**Critical design choice:** 9 PCA components were chosen to match the 9-qubit quantum circuit — deliberately trading 77.99% of variance for quantum compatibility. Both classical and quantum classifiers operate on the **identical feature space**, isolating the quantum kernel as the sole experimental variable.

---

## Project Structure

```
QuantaLeaf/
├── app/
│   └── app.py                    # Streamlit research platform (5 pages)
├── src/
│   ├── train_resnet.py            # ResNet50 fine-tuning pipeline
│   └── shap_on_resnet_features.py # SHAP analysis on PCA features
├── data/                          # Raw image data (not tracked by git)
├── features/                      # Extracted ResNet50 features (.npy)
├── models/
│   └── resnet50_potato.pth        # Trained model weights (not tracked)
├── results/
│   ├── classical/                 # SVM · RF · KNN figures
│   ├── training/                  # ResNet50 training curves
│   ├── quantum/                   # QSVM circuit diagrams · confusion matrices
│   ├── kta/                       # KTA scatter · kernel matrices · summary
│   ├── gradcam/                   # Grad-CAM attention grids
│   └── shap/                      # SHAP heatmaps · beeswarm plots
├── notebooks/                     # Exploratory Jupyter notebooks
├── BIOINFORMATICS_JUSTIFICATION.md
├── DEFENSE_QA_COMPLETE.md
├── REPRODUCIBILITY.md
├── requirements.txt
└── README.md
```

---

## Quick Start

### Prerequisites
- Python 3.11.x
- Windows 10/11, macOS, or Linux
- CPU-only (no GPU required)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Nadeem786087/QuantaLeaf.git
cd QuantaLeaf

# 2. Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

### Reproduce Results

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full step-by-step guide to re-running all experiments.

---

## Dataset

**Potato Disease Detection Dataset** — Mitesh, Kaggle (2024) · MIT License

| Class | Images |
|-------|--------|
| Early Blight (*Alternaria solani*) | 1,000 |
| Late Blight (*Phytophthora infestans*) | 1,000 |
| Healthy | 152 |
| **Total** | **2,152** |

Split: 80/20 stratified · Oversampled to 800 per class (train) · n=431 validation

The `data/` directory is excluded from this repository. Download the dataset from Kaggle and place images in `data/train/` following the structure in `REPRODUCIBILITY.md`.

---

## Technology Stack

| Component | Library | Version |
|-----------|---------|---------|
| Deep Learning | PyTorch | 2.12.0 |
| Quantum ML | Qiskit + QML | 1.0.2 + 0.7.2 |
| Spatial XAI | pytorch-grad-cam | 1.5.5 |
| Feature XAI | SHAP | 0.46.0 |
| Classical ML | scikit-learn | 1.9.0 |
| App | Streamlit | 1.58.0 |
| Visualisation | Matplotlib + Seaborn | 3.10.9 + 0.13.2 |

Full pinned dependency list: [`requirements.txt`](requirements.txt)

---

## Limitations

- **Domain gap:** All images from controlled laboratory conditions (PlantVillage-style). Real-world field performance estimated 30–60% lower (Mohanty et al., 2016).
- **Quantum sample size:** n=60 test samples → 95% CIs span ~15 percentage points. Quantum comparisons are statistically underpowered.
- **No quantum advantage:** QSVM-PauliX matches SVM-RBF at equal sample size (both 90.00%). This work demonstrates quantum *feasibility*, not quantum *advantage*.
- **Simulation only:** All quantum results use statevector simulation. Real hardware (IBM Q / IonQ) would introduce decoherence and gate errors.
- **KTA validation (n=3):** The r = 0.996 result is a proof-of-concept observation across three kernels, not a statistically powered validation. Cross-domain replication is required.

---

## Future Work

- [ ] Field validation with smartphone imagery (real-world domain shift test)
- [ ] Real quantum hardware execution — IBM Q / IonQ
- [ ] Extension to tomato, pepper, eggplant disease classification
- [ ] Matched-sample classical vs. quantum comparison (control training size)
- [ ] Manuscript submission: *Computers and Electronics in Agriculture* (Q1, IF ≈ 8.0)

---

## Citation

If you use this work, please cite:

```bibtex
@thesis{nadeem2026quantaleaf,
  title     = {QuantaLeaf: A Quantum-Classical Hybrid Framework for
               Interpretable Potato Leaf Disease Diagnosis},
  author    = {Nadeem, Muhammad},
  year      = {2026},
  school    = {GC University Faisalabad},
  type      = {BS Bioinformatics Final Year Project},
  supervisor = {Dr. Muhammad Shahid}
}
```

---

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.

Dataset: Potato Disease Detection Dataset (Mitesh, Kaggle, 2024) — MIT License.

---

<p align="center">
  <sub>
    QuantaLeaf v3.0 · BS Bioinformatics Final Year Project · GC University Faisalabad · June 2026<br>
    Research platform — not a clinical diagnostic tool
  </sub>
</p>