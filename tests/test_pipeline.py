import io
import os

import numpy as np
import pytest
from PIL import Image

from src.data import ROOT, ROWS
from src.evaluation import score
from src.models import alignment, fidelity, project


def test_unique():
    assert (
        len(ROWS)
        == len({r["group"] for r in ROWS})
        == len({r["sha"] for r in ROWS})
        == 170
    )
    assert sum(r["split"] == "test" for r in ROWS) == 49


def test_projection():
    x = np.random.default_rng(4).normal(size=(40, 18))
    a, b, _ = project(x[:30], x[30:])
    assert a.shape == (30, 9) and b.shape == (10, 9)
    np.testing.assert_array_equal(a, project(x[:30], x[30:] * 100)[0])


def test_kernels():
    x = np.random.default_rng(5).normal(size=(6, 9))
    for name in ["Z", "ZZ", "PauliX"]:
        k, v = fidelity(x, x[:1], name)
        np.testing.assert_allclose(k[0], v[0], atol=1e-9)
        assert np.linalg.eigvalsh(k).min() > -1e-9
        assert 0 <= alignment(k, np.arange(6) % 3) <= 1.00001


def test_intervals():
    y = np.arange(12) % 3
    assert score(y, y)["ci"] == [1.0, 1.0]


def test_samples():
    with np.load(ROOT / "samples.npz") as d:
        for i in ("0_", "1_", "2_"):
            assert np.isclose(d[i + "logit"], d[i + "base"] + d[i + "phi"].sum())
            assert np.isclose(d[i + "probs"].sum(), 1)


@pytest.mark.skipif(not os.getenv("CHECK_UPLOADS"), reason="Requires ImageNet weights")
def test_uploads():
    from app import upload

    with np.load(ROOT / "samples.npz") as d:
        for i in ("0_", "1_", "2_"):
            b = io.BytesIO()
            Image.fromarray(d[i + "image"]).save(b, format="PNG")
            _, r = upload(b.getvalue())
            for k in ("probs", "phi", "cam"):
                np.testing.assert_allclose(r[k], d[i + k], atol=1e-5)
    with pytest.raises(OSError):
        upload(b"invalid")
