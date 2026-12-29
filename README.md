# QuantaLeaf · potato leaf classification

![Python](https://img.shields.io/badge/Python-3.12-176585) ![Framework](https://img.shields.io/badge/Qiskit-1.4.5-176585) ![License](https://img.shields.io/badge/license-MIT-526575) [![Checks](https://github.com/Nadeem786087/QuantaLeaf/actions/workflows/checks.yml/badge.svg)](https://github.com/Nadeem786087/QuantaLeaf/actions/workflows/checks.yml) [![Explorer](https://img.shields.io/badge/Streamlit-live_demo-087A73)](https://quantaleaf-nadeem.streamlit.app/)

**Does a simulated quantum kernel improve classification when every model sees the same leaves?** In this small reanalysis, the RBF support vector machine classified 45 of 49 held-out leaves correctly. Pauli X classified 44. The difference is one leaf. No quantum advantage is claimed.

This repository revisits my BS Bioinformatics thesis at Government College University Faisalabad. [Open the explorer source](app.py) or [inspect the exact split](configs/images.json).

```mermaid
flowchart TD
 A[One image per mapped leaf] --> B[Frozen ResNet50]
 B --> C[Train-only scaling and nine PCs]
 C --> D[Classical models]
 C --> E[Qiskit statevector kernels]
 D --> F[Common held-out leaves]
 E --> F
 D --> G[Logistic Grad-CAM and linear SHAP]
```

## Dataset and validation

[PlantVillage colour images and leaf map](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a) are pinned by Git blob ID. Group keys combine the potato class and mapped leaf ID. One photo per unique leaf was sampled with seeds 42, 43 and 44 in the table order. The manifest fixes the sample and assignment. The loader verifies hashes and rejects identical pixels.

| Class | Development | Holdout |
| --- | ---: | ---: |
| Early blight | 50 | 20 |
| Late blight | 50 | 20 |
| Healthy | 21 | 9 |
| Total | 121 | 49 |

Images are resized to 224 × 224 and ImageNet-normalised. The frozen ImageNet V2 encoder yields 2,048 pooled features. Standardisation, full-SVD PCA and range scaling to a training range of −1 to 1 are fitted separately inside each stratified development fold, then refitted on all 121 development leaves. Hyperparameters are fixed. The holdout is exploratory because earlier analyses used the same source collection.

## Verified comparison

| Model | Five-fold mean accuracy | Correct / 49 | Accuracy and 95% interval | Balanced accuracy | Centred training alignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| RBF SVM | 87.6% | 45 | 91.8% [83.7, 98.0] | 89.3% | — |
| Random forest | 82.7% | 44 | 89.8% [81.6, 95.9] | 87.6% | — |
| 7-NN | 83.4% | 43 | 87.8% [77.6, 95.9] | 85.9% | — |
| Logistic regression | 80.3% | 43 | 87.8% [79.6, 95.9] | 83.9% | — |
| Z | 85.1% | 43 | 87.8% [77.6, 95.9] | 85.9% | 0.378 |
| ZZ | 64.5% | 34 | 69.4% [59.2, 77.6] | 56.7% | 0.135 |
| Pauli X | 85.9% | 44 | 89.8% [81.6, 98.0] | 87.6% | 0.414 |

Intervals are 2,000 class-stratified percentile bootstrap replicates of fixed holdout predictions. The kernel comparison varies only the feature map among the three simulated QSVMs. Each uses two repetitions, nine qubits and exact squared state overlaps on a classical CPU. Training alignment is the normalised inner product of centred fidelity and class-match matrices. It cannot measure generalisation by itself. Timing covers extraction and evaluation after model loading.

## Explainability

The image demo uses the differentiable logistic head. Grad-CAM differentiates its predicted logit through the projection into the last convolutional tensor. Exact interventional linear SHAP is the coefficient times each component's deviation from its training mean. The code checks that the baseline and nine contributions sum to the logit. These explanations apply only to that head. The three bundled examples are the first holdout image of each class. [Sample source hashes](metrics.json) identify them.

**Historical results.** Earlier image-level splits shared 8 and 13 mapped leaf groups across training and test. Treat `leaf_results.json`, `balanced_results.json` and `results/` as historical. The current benchmark supersedes those comparisons. The earlier scripts are archived in [Git history](https://github.com/Nadeem786087/QuantaLeaf/tree/589c23cbecd0d35aec5d6262825229207bda3b23).
## Run locally

Use CPython 3.12 on Linux x86-64. Start in a new environment. The explorer reads committed artefacts and can run before the benchmark. Run the last two commands separately.

```bash
git clone https://github.com/Nadeem786087/QuantaLeaf.git
cd QuantaLeaf
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest tests -q
python run.py
python -m streamlit run app.py
```

The first full run downloads 170 images and the public ResNet50 V2 weights. Set IMAGE_CACHE to a writable image directory. Set CHECK_UPLOADS=yes when running pytest to include the weight-dependent PNG round-trip check. The default examples load without a network request. Uploaded leaves use the trained projection and an on-demand frozen encoder. Existing app/app.py deployments forward to the root app. Code is covered by the existing [MIT license](LICENSE).

The recorded CPU run took 79.8 seconds on the development machine. Timing excludes environment setup and varies by host. [Machine-readable results](metrics.json) include unrounded metrics. The initial local suite passed 7 tests. The badge above tracks the independent GitHub workflow.

## Repository guide

| Path | Purpose |
| --- | --- |
| [configs](configs/) | Versioned inputs and integrity checks |
| [src/data.py](src/data.py) | Input validation and loading |
| [src/models.py](src/models.py) | Model definitions |
| [src/evaluation.py](src/evaluation.py) | Splits and uncertainty estimates |
| [src/explainability.py](src/explainability.py) | Attribution diagnostics |
| [tests](tests/) | Offline checks and Streamlit AppTest |
| [notebooks/inspect.ipynb](notebooks/inspect.ipynb) | Read-only benchmark walkthrough |
| [ui](ui/) · [app.py](app.py) | Explorer components and entry point |

## Limits and next checks

Only nine healthy leaves were held out. Leaf IDs cannot rule out shared plants or acquisition conditions. A field dataset with independent farms and devices is needed. The model does not screen out irrelevant uploads. No disease management decision should rely on its score.

## Credit and citation

This is a software project. Cite the original data source separately. The refactor and reruns used AI assistance. Third-party datasets and pretrained weights retain their own terms.

```bibtex
@misc{nadeem2026q,
  author = {Nadeem, Muhammad},
  title = {QuantaLeaf · potato leaf classification},
  year = {2026},
  howpublished = {GitHub software repository},
  url = {https://github.com/Nadeem786087/QuantaLeaf}
}
```
