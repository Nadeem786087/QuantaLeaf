"""Frozen encoder, train-only projection, classical and exact simulated kernels."""

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from torchvision import models, transforms

SEED = 42
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def encoder():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    return torch.nn.Sequential(*list(net.children())[:-2]).eval().requires_grad_(False)


def project(train, test):
    prep = make_pipeline(
        StandardScaler(),
        PCA(n_components=9, svd_solver="full"),
        MinMaxScaler(feature_range=(-1, 1)),
    )
    return prep.fit_transform(train), prep.transform(test), prep


def classical():
    return {
        "RBF": SVC(C=10),
        "Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "7-NN": KNeighborsClassifier(7),
        "Logistic": LogisticRegression(max_iter=1000),
    }


def fidelity(a, b, name):
    from qiskit.circuit.library import PauliFeatureMap, ZFeatureMap, ZZFeatureMap
    from qiskit.quantum_info import Statevector

    circuits = {
        "Z": ZFeatureMap(9, reps=2),
        "ZZ": ZZFeatureMap(9, reps=2),
        "PauliX": PauliFeatureMap(9, paulis=["X"], reps=2),
    }
    states = np.stack(
        [
            Statevector.from_instruction(circuits[name].assign_parameters(v)).data
            for v in np.vstack([a, b])
        ]
    )
    k = np.abs(states @ states[: len(a)].conj().T) ** 2
    if not np.allclose(np.diag(k), 1):
        raise ValueError("Invalid diagonal")
    return k[: len(a)], k[len(a) :]


def alignment(k, y):
    def center(m):
        return m - m.mean(0) - m.mean(1, keepdims=True) + m.mean()

    a = center(k)
    b = center((y[:, None] == y).astype(float))
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-12:
        raise ValueError("Degenerate kernel")
    return float(np.sum(a * b) / norm)
