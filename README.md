# QuantaLeaf | Comparing classifiers on potato leaf images

The feature workflow uses frozen ImageNet ResNet50 representations. The interactive app uses a separate ResNet50 classification head. The image demo does not perform quantum inference.

## Recheck the comparison
Use the original project environment and original labelled images. Rebuild the manifest and inspect image families before splitting. Keep images of one leaf or plant together when identifiers exist. After running src/balance_data.py and src/extract_features.py in order, run `python compare_clean.py` from the repository root. Run `python compare_clean.py --quantum` for a complete comparison including the three simulated kernels.

The script checks row labels, removes exact duplicate files within partitions and rejects byte-identical images across partitions. It samples 150 unique training and 60 validation images separately, then fits scaling and nine PCA components on the 150 training images only. The results/clean_comparison directory records hashes and per-image predictions. Archive each run before repeating. Random seeds alone may not control all backend sampling. Record the simulator configuration.

The original validation data have been inspected previously. This is an exploratory comparison. Exact hashes do not detect recompressed images or multiple views of one leaf. Use an untouched group-held-out dataset before making performance claims. Run test_split.py for a synthetic classical smoke test. The full images, weights and Qiskit runtime were not tested here.

Train with src/train_resnet.py or use a verified matching checkpoint. Test with the checkpoint absent, corrupted and valid. In the first two cases no scores should appear. Verify the three label indices and compare app predictions with an offline run on known examples.

## Quick Start

### Prerequisites
- Python 3.11.x
- Windows 10/11, macOS, or Linux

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

## Dataset

**Potato Disease Detection Dataset** — Mitesh, Kaggle (2024) · MIT License

| Class | Images |
|-------|--------|
| Early Blight (*Alternaria solani*) | 1,000 |
| Late Blight (*Phytophthora infestans*) | 1,000 |
| Healthy | 152 |
| **Total** | **2,152** |

Split: 80/20 stratified · Oversampled to 800 per class (train) · n=431 validation

Place the three Potato___ class folders under `archive (4)/` as defined in src/dataset.py. Create data/ before running src/dataset.py. Use a clean project folder when regenerating features. Historical figures and scores may reflect overlap between oversampled rows. Recompute before citing accuracy.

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
