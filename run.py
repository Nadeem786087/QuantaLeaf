import argparse
import json
import time

import numpy as np
import torch

from src.data import ROOT, ROWS, images
from src.evaluation import evaluate
from src.explainability import explain
from src.models import encoder, transform

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=type(ROOT), default=ROOT)
    dest = parser.parse_args().out
    dest.mkdir(parents=True, exist_ok=True)
    photos = images()
    net = encoder()
    start = time.perf_counter()
    with torch.no_grad():
        x = torch.cat(
            [
                net(torch.stack([transform(im) for im in photos[i : i + 8]])).mean(
                    (2, 3)
                )
                for i in range(0, len(photos), 8)
            ]
        ).numpy()
    report, params = evaluate(x, ROWS)
    report["seconds"] = time.perf_counter() - start
    np.savez_compressed(dest / "projection.npz", **params)
    samples = {}
    for j, label in enumerate(report["labels"]):
        idx = next(
            i
            for i, r in enumerate(ROWS)
            if r["split"] == "test" and r["label"] == label
        )
        im = photos[idx]
        result = explain(net, im, params)
        samples[str(j) + "_image"] = np.asarray(im)
        samples.update({str(j) + "_" + k: v for k, v in result.items()})
        report.setdefault("sample_blobs", []).append(ROWS[idx]["sha"])
    np.savez_compressed(dest / "samples.npz", **samples)
    (dest / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["scores"])
