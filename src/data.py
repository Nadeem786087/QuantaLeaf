"""Read the pinned sample manifest and verify both downloaded and cached images."""

import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "configs/images.json").read_text())
ROWS = MANIFEST["images"]
BASE = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"


def load(row):
    cache = Path(os.getenv("IMAGE_CACHE", ROOT / ".cache"))
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / row["sha"]
    if f.exists():
        b = f.read_bytes()
    else:
        for ref in [MANIFEST["revision"], "master"]:
            try:
                with urlopen(
                    BASE + ref + "/" + quote(row["path"]), timeout=50
                ) as response:
                    b = response.read()
                break
            except OSError:
                if ref == "master":
                    raise
    if hashlib.sha1(("blob %d\0" % len(b)).encode() + b).hexdigest() != row["sha"]:
        raise ValueError("Image integrity failure " + row["path"])
    if not f.exists():
        f.write_bytes(b)
    return Image.open(io.BytesIO(b)).convert("RGB")


def images():
    with ThreadPoolExecutor(6) as pool:
        pics = list(pool.map(load, ROWS))
    if len({hashlib.sha256(p.tobytes()).digest() for p in pics}) != len(pics):
        raise ValueError("Repeated pixel content")
    return pics
