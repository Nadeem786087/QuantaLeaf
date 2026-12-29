# QuantaLeaf | Do simulated quantum kernels help classify potato leaf images?

**Undergraduate thesis · Government College University Faisalabad · 2026**

A classical RBF support vector machine correctly classified 57 of 60 images in a new PlantVillage experiment. The best simulated quantum kernel on that split, Pauli X, classified 54. All three quantum kernels missed every healthy image in this small, imbalanced test set. Overall accuracy obscured that failure.

## December 2026 reanalysis

| Classifier | Original class mix, correct / 60 | Balanced accuracy on that split | Equal class counts, correct / 60 |
|---|---:|---:|---:|
| RBF SVM | 57 | 96.4% | 56 |
| Random forest | 54 | 78.6% | 56 |
| 7 nearest neighbours | 52 | 61.9% | 54 |
| Z kernel | 53 | 63.1% | 50 |
| ZZ kernel | 48 | 57.1% | 49 |
| Pauli X kernel | 54 | 64.3% | 50 |

The first split used 70 early blight, 70 late blight and 10 healthy training images, with 28, 28 and 4 held out. After inspecting performance, I examined a balanced sample of 50 training and 20 test images per class. It reuses some images, so it is a sensitivity check. Neither experiment establishes a quantum advantage. Both used simulation on a CPU.

## Methods and audit trail

- Public [PlantVillage colour images](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color) were sampled deterministically. The script verifies Git blob hashes and refuses duplicate decoded pixels within each experiment. The original thesis image archive was unavailable. Exact duplicate checks cannot rule out multiple views of the same plant.
- Frozen ImageNet ResNet50 V2 weights produce 2,048 features. Standardisation, nine-component PCA and min–max scaling are fitted only on the 150 training images. All six models use the same representations and partitions in each experiment.
- The classical SVM uses C=10. Kernel SVMs use C=1 and squared statevector overlaps for two repetitions of nine-qubit circuits. These are fixed choices. Kernel-specific tuning, external field images and plant-level splitting remain future checks.
- [Initial run](leaf_results.json) and [balanced sensitivity](balanced_results.json) contain source hashes, labels, test predictions and confusion matrices. Rows are true classes and columns are predictions in early blight, late blight, healthy order.

## Reproduce

Use a new Python 3.12 environment. CPU wheels for PyTorch can be obtained from the official PyTorch CPU index.

```sh
python -m pip install -r requirements-leaf.txt
python reproduce_leaf.py
```

The script downloads image files and pretrained weights. Keep images/ local. Original plots, stored CSVs and the Streamlit visualisations describe earlier experiments using a pooled split with potential overlap. Use the JSON outputs above for the new comparison.

## Image demo

The app uses a separate trained classification head. In the original thesis environment install requirements.txt, supply a matching trained models/resnet50_potato.pth and run `streamlit run app/app.py`. Without verified weights the demo cannot be used for prediction. The app checkpoint is independent of the feature extractor used above.

Muhammad Nadeem • BS Bioinformatics thesis under Dr Muhammad Shahid. Code and documentation revised with AI assistance. [Code licence](LICENSE). Source images retain their own terms.
