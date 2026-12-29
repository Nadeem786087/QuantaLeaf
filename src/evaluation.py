import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from .explainability import export
from .models import SEED, alignment, classical, fidelity, project


def score(y, p):
    rng = np.random.default_rng(SEED)
    hits = p == y
    sub = [np.flatnonzero(y == label) for label in np.unique(y)]
    boot = np.hstack([rng.choice(ids, (2000, len(ids))) for ids in sub])
    return dict(
        correct=int(hits.sum()),
        accuracy=float(hits.mean()),
        ci=np.quantile(hits[boot].mean(1), [0.025, 0.975]).tolist(),
        balanced=balanced_accuracy_score(y, p),
        confusion=confusion_matrix(y, p).tolist(),
    )


def compare(x, y, tr, te):
    a, b, prep = project(x[tr], x[te])
    results = {}
    for name, model in classical().items():
        model.fit(a, y[tr])
        results[name] = score(y[te], model.predict(b))
        if name == "Logistic":
            params = export(prep, model, a)
    for name in ("Z", "ZZ", "PauliX"):
        k, v = fidelity(a, b, name)
        p = SVC(kernel="precomputed").fit(k, y[tr]).predict(v)
        results[name] = score(y[te], p)
        results[name]["train_alignment"] = alignment(k, y[tr])
    return results, params


def evaluate(x, rows):
    y = np.array([r["label"] for r in rows])
    if len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Repeated leaf ID")
    train = np.array([r["split"] == "train" for r in rows])
    dev = np.flatnonzero(train)
    test = np.flatnonzero(~train)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = []
    for i, j in cv.split(dev, y[dev]):
        scores, _ = compare(x, y, dev[i], dev[j])
        folds.append({k: r["accuracy"] for k, r in scores.items()})
        print(folds[-1], flush=True)
    scores, params = compare(x, y, dev, test)
    for name, row in scores.items():
        row["cv"] = float(np.mean([f[name] for f in folds]))
    return dict(
        scores=scores,
        folds=folds,
        labels=np.unique(y).tolist(),
        train=len(dev),
        test=len(test),
    ), params
