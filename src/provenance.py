"""Keep track of the data and software used in a run."""
import hashlib
import json
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import config as C


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def split_hashes():
    return {s: sha256(C.DATA / f"{s}.csv") for s in ("train", "val", "test")}


def check_splits(expected):
    if expected != split_hashes():
        raise ValueError("Data split files changed. Re-run preparation and scoring.")


def versions():
    out = {}
    for name in ("torch", "transformers", "huggingface_hub", "datasets",
                 "scikit-learn", "pandas", "numpy", "matplotlib"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out
