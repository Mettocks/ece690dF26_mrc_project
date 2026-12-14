"""One encrypted inference for the demo notebook, run in its own process.

    python demo/demo_runner.py --model <export>/client --image input.npy \
        --host 192.168.3.100 --port 50690 [--result result.json]

The notebook (demo/demo.ipynb) starts this script once per Run, so the peak
memory it reports belongs to that one inference and nothing else: a fresh
process, with only NumPy and the _hemm module loaded (deploy/client.py from
the torch-free NumPy client). It prints one JSON object per line on stdout so
the notebook can show progress:

    {"event": "stage", "stage": "keygen"}
    {"event": "layer", "index": 3, "count": 13, "name": "features.7", ...}
    {"event": "done", ...the result...}
    {"event": "error", "message": "..."}

--image is a .npy holding one normalized float32 image [1, 3, H, W] at the
export's input size (the notebook's input sources write it).

Times in the result:
    inference_s  first encrypt (connect) through the last decrypt and the
                 classifier: what the banner shows
    he_s         the encrypted conv layers only (network round trips included)
    head_s       avgpool + classifier
    keygen_s     key generation, done once per process before the inference
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def run(args) -> dict:
    from benchmark.memory import PeakTracker, rss_bytes   # stdlib only
    rss_bare = rss_bytes()
    tracker = PeakTracker()

    emit("stage", stage="loading model")
    import numpy as np
    try:
        from deploy import numpy_ops as ops
        from deploy.client import encrypted_features
        from deploy.model_format import load_client_model
    except ImportError as e:
        raise RuntimeError(f"could not import the NumPy client in deploy/ ({e}). The demo needs "
                           "deploy/client.py (the torch-free client) in the repo.") from e
    from src.HEMatMul.client.hemm_client import HEMMClient
    from src.HEMatMul.he_common import HEParams
    from src.network import NetworkConfig
    from src.protocol import ComputationPlan, Hello

    model = load_client_model(args.model)
    layers = model["layers"]
    plan = ComputationPlan.from_dict(model["plan"])
    ring_dim = args.ring_dim or int(model["metadata"].get("ring_dim", 16384))
    x = np.load(args.image, allow_pickle=False).astype(np.float32, copy=False)
    if x.ndim == 3:
        x = x[None]
    size = int(model["image"]["size"])
    if x.shape != (1, 3, size, size):
        raise ValueError(f"input is {tuple(x.shape)}, the model expects (1, 3, {size}, {size})")
    rss_after_imports = rss_bytes()

    emit("stage", stage="generating keys")
    t0 = time.perf_counter()
    client = HEMMClient(HEParams(ring_dim=ring_dim, plain_modulus=int(model["plain_modulus"]),
                                 security=args.security))
    with tempfile.TemporaryDirectory(prefix="demo-keys-") as key_dir:
        hello = Hello.from_client(client, key_dir)
    keygen_s = time.perf_counter() - t0
    tracker.phase()

    count = len(plan.layers)
    names = [spec.name for spec in plan.layers]
    done = {"i": 0}

    def log(_line):
        # encrypted_features logs once per finished layer
        i = done["i"]
        done["i"] += 1
        emit("layer", index=i + 1, count=count, name=names[i] if i < count else "?",
             elapsed_s=time.perf_counter() - t_start)

    emit("stage", stage=f"encrypted inference on {args.host}:{args.port}", count=count)
    t_start = time.perf_counter()
    feats, rows = encrypted_features(client, hello, plan, layers, x,
                                     NetworkConfig(args.host, args.port), tracker,
                                     args.batch_cts, log)
    he_s = time.perf_counter() - t_start

    emit("stage", stage="classifier")
    t0 = time.perf_counter()
    logits = ops.run_head(model["head"], feats)[0] if model["head"] is not None else None
    head_s = time.perf_counter() - t0
    inference_s = time.perf_counter() - t_start
    tracker.phase()

    top = []
    if logits is not None:
        order = np.argsort(-logits)[:5]
        z = logits - logits.max()
        p = np.exp(z) / np.exp(z).sum()
        top = [{"class": int(c), "logit": float(logits[c]), "prob": float(p[c])} for c in order]

    meta = model["metadata"]
    return {
        "model": meta.get("name") or plan.model,
        "arch": meta.get("arch"),
        "image_size": size,
        "ring_dim": ring_dim,
        "host": args.host, "port": args.port,
        "input_ciphertexts": int(sum(r["input_cts"] for r in rows)),
        "bytes_sent": int(sum(r["bytes_sent"] for r in rows)),
        "bytes_received": int(sum(r["bytes_received"] for r in rows)),
        "inference_s": inference_s, "he_s": he_s, "head_s": head_s, "keygen_s": keygen_s,
        "peak_rss_bytes": int(tracker.overall),
        "rss_bare_bytes": rss_bare, "rss_after_imports_bytes": rss_after_imports,
        "top": top,
        "layers": rows,
        "pid": os.getpid(),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="client folder from deploy/export_client.py")
    p.add_argument("--image", required=True, help=".npy, normalized float32 [1, 3, H, W]")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=50690)
    p.add_argument("--batch-cts", type=int, default=128)
    p.add_argument("--ring-dim", type=int, default=0, help="0: from the export")
    p.add_argument("--security", default="128_classic")
    p.add_argument("--result", help="also write the result JSON here")
    args = p.parse_args(argv)
    try:
        result = run(args)
    except Exception as e:  # report to the notebook, which shows it on the banner
        emit("error", message=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        return 1
    if args.result:
        Path(args.result).write_text(json.dumps(result, indent=2))
    emit("done", **result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
