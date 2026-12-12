"""On-disk format of the deployment client's model: a folder of JSON + .npy files, no torch.

    <client dir>/
        manifest.json         format, plain modulus, plan, per-layer scalars, head layout
        layers/<i>_<name>.npy one file per per-layer array (bias_q, kept_rows, requant, ...)
        head/<name>.npy       classifier weights (memory-mapped when loaded)

export_client.py writes it on the GPU machine (with torch); load_client_model
reads it on the board with NumPy only. Everything is a plain .npy, so the
folder can be inspected with np.load and copied with scp/rsync.

The folder holds no conv weights: those stay with the server (server.pt).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CLIENT_FORMAT = 1
MANIFEST = "manifest.json"

# Per-layer arrays the client needs between layers. Everything else in a
# layer entry is a JSON scalar or tuple.
LAYER_ARRAYS = ("bias_q", "kept_rows", "requant_multiplier", "requant_shift", "output_scale")


def _npy(directory: Path, rel: str, array: np.ndarray) -> str:
    path = directory / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)
    return rel


def _jsonable(v):
    if isinstance(v, tuple):
        return list(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def save_client_model(directory, *, plain_modulus: int, plan: dict, layers: list[dict],
                      head: dict | None, image: dict, metadata: dict) -> Path:
    """Write the client folder.

    layers: per conv layer, NumPy arrays for LAYER_ARRAYS (None where absent)
    and plain values for the rest. head: {"avgpool": (h, w) or None,
    "classifier": [{"op": "linear", "weight": array, "bias": array,
    "row_scale": array or None}, {"op": "relu"}, ...]} or None.
    image: {"size", "mean", "std"}.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out_layers = []
    for i, layer in enumerate(layers):
        entry = {}
        for key, value in layer.items():
            if key in LAYER_ARRAYS:
                entry[key] = None if value is None else _npy(
                    directory, f"layers/{i:02d}_{layer['name']}.{key}.npy", np.asarray(value))
            else:
                entry[key] = _jsonable(value)
        out_layers.append(entry)
    out_head = None
    if head is not None:
        ops = []
        for j, op in enumerate(head["classifier"]):
            entry = {"op": op["op"]}
            for key in ("weight", "bias", "row_scale"):
                if op.get(key) is not None:
                    entry[key] = _npy(directory, f"head/{j:02d}_{op['op']}.{key}.npy", op[key])
            ops.append(entry)
        out_head = {"avgpool": _jsonable(head.get("avgpool")), "classifier": ops}
    manifest = {"format": CLIENT_FORMAT, "plain_modulus": int(plain_modulus), "plan": plan,
                "image": _jsonable(image), "layers": out_layers, "head": out_head,
                "metadata": _jsonable(metadata)}
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return directory


def load_client_model(directory, load_head: bool = True, mmap_head: bool = True) -> dict:
    """Read the client folder. Arrays come back as NumPy arrays; tuples as lists.

    The head's weights are memory-mapped by default (mmap_head), so they are
    read from disk as the classifier uses them instead of all at load time.
    """
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST).read_text())
    if manifest.get("format") != CLIENT_FORMAT:
        raise ValueError(f"{directory}: unsupported client model format {manifest.get('format')}")
    for layer in manifest["layers"]:
        for key in LAYER_ARRAYS:
            if layer.get(key) is not None:
                layer[key] = np.load(directory / layer[key], allow_pickle=False)
    head = manifest.get("head")
    if head is not None and load_head:
        for op in head["classifier"]:
            for key in ("weight", "bias", "row_scale"):
                if key in op:
                    op[key] = np.load(directory / op[key], allow_pickle=False,
                                      mmap_mode="r" if mmap_head and key == "weight" else None)
    elif not load_head:
        manifest["head"] = None
    return manifest
