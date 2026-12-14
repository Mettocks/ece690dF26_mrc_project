"""Torch-free encrypted-inference client for the AUP-ZU3 board (NumPy + the _hemm module).

    python -m deploy.client --model runs/deploy/m/client --images runs/deploy/m/images.npy \
        --host 192.168.2.1 --port 50690 [--reference runs/deploy/m/reference.npz] \
        [--report client.json]

It talks to the same server, over the same protocol, as
benchmark/bench_client.py (src.protocol.ClientSession, src.network), and does
the same work per conv layer, with NumPy in place of torch:

    im2col of the kept columns of X', one streamed part of about --batch-cts
    ciphertexts at a time; encrypt (HEMMClient, OpenFHE BFV); send; after the
    last part, receive and decrypt the product; bias, ReLU, max-pool,
    requantize (deploy.numpy_ops).

After the last conv it runs the fp32 avgpool + classifier on the dequantized
features and prints the predicted class. With --reference (written by
deploy/export_client.py with torch) it checks that the decrypted features
equal the torch integer path exactly and that the logits agree.

The model folder comes from deploy/export_client.py; the server must load the
server.pt written by the same export.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.memory import PeakTracker, rss_bytes  # noqa: E402  (stdlib only)

RSS_BARE = rss_bytes()

import numpy as np  # noqa: E402

from deploy import numpy_ops as ops  # noqa: E402
from deploy.model_format import load_client_model  # noqa: E402
from src.HEMatMul.client.hemm_client import HEMMClient  # noqa: E402
from src.HEMatMul.he_common import HEParams  # noqa: E402
from src.network import NetworkConfig, connect  # noqa: E402
from src.protocol import ClientSession, ComputationPlan, Hello  # noqa: E402

try:
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
except (OSError, AttributeError):
    _malloc_trim = None


def release_memory() -> None:
    if _malloc_trim is not None:
        _malloc_trim(0)


def encrypted_features(client, hello, plan, layers, x, config, tracker=None, batch_cts=128,
                       log=None):
    """One encrypted pass through the conv layers. Returns (features float64, per-layer rows).

    x: one normalized image [1, 3, H, W]. batch_cts > 0 streams each layer's
    X' in parts of about that many ciphertexts; 0 sends each layer whole.
    """
    t = client.plain_modulus
    rows = []
    with connect(config, retries=100, retry_delay=0.1) as conn:
        session = ClientSession(conn)
        session.start(hello, plan)
        x_q = ops.quantize_input(layers[0], x)                         # [1, C, H, W] int64
        if tracker is not None:
            tracker.phase()
        for i, (spec, layer) in enumerate(zip(plan.layers, layers)):
            t_layer = time.perf_counter()
            sent0, recv0 = conn.bytes_sent, conn.bytes_received
            out_hw = ops.output_size(x_q.shape[-2], x_q.shape[-1], layer["kernel_size"],
                                     layer["stride"], layer["padding"], layer["dilation"])
            stats = {"encrypt_s": 0.0, "cts": 0, "parts": 0}

            def encrypt_columns(start, stop, x_q=x_q, layer=layer, spec=spec, stats=stats):
                t0 = time.perf_counter()
                X = ops.im2col_columns(x_q, layer, layer["kept_rows"][start:stop])
                package = client.encrypt(X, copy_pack=spec.copy_pack)
                stats["encrypt_s"] += time.perf_counter() - t0
                stats["cts"] += package.num_objects
                stats["parts"] += 1
                return package

            if batch_cts:
                columns = max(1, batch_cts // spec.chunks(client.ring_dim))
                result = session.run_layer_streamed(encrypt_columns, columns)
            else:
                result = session.run_layer(encrypt_columns(0, spec.n))
            t0 = time.perf_counter()
            Y = client.decrypt(result)                                  # [M, C], centered mod t
            del result
            acc = ops.centered_mod(Y[None] + layer["bias_q"], t)
            del Y
            acc = ops.matrix_to_feature_map(acc, out_hw)
            x_q = ops.finish_layer(layer, acc, last=i + 1 == len(layers))
            del acc
            row = {"layer": spec.index, "name": spec.name, "input_cts": stats["cts"],
                   "parts": stats["parts"], "im2col_encrypt_s": stats["encrypt_s"],
                   "decrypt_post_s": time.perf_counter() - t0,
                   "layer_s": time.perf_counter() - t_layer,
                   "bytes_sent": conn.bytes_sent - sent0,
                   "bytes_received": conn.bytes_received - recv0}
            if tracker is not None:
                row["peak_rss_bytes"] = tracker.phase()
            rows.append(row)
            if log:
                log(f"  {spec.name:<12} {row['input_cts']:>5} cts  im2col+encrypt "
                    f"{row['im2col_encrypt_s']:7.2f}s  layer {row['layer_s']:7.2f}s" +
                    (f"  peak {row['peak_rss_bytes'] / 2**20:6.0f} MiB" if tracker else ""))
            release_memory()
        session.finish()
    return x_q, rows


def load_images(path, image_meta: dict) -> np.ndarray:
    """images.npy from export_client (normalized float32 NCHW), or uint8 NHWC frames."""
    x = np.load(path, allow_pickle=False)
    if x.dtype == np.uint8:
        x = ops.normalize_image(x, image_meta["mean"], image_meta["std"])
    if x.ndim == 3:
        x = x[None]
    return x.astype(np.float32, copy=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="client folder from deploy/export_client.py")
    parser.add_argument("--images", required=True,
                        help=".npy of normalized float32 [B,3,H,W] (export_client's images.npy) "
                             "or uint8 [B,H,W,3] frames already resized to the model's input size")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ring-dim", type=int, default=0, help="0: from the export")
    parser.add_argument("--security", default="128_classic")
    parser.add_argument("--batch-cts", type=int, default=128,
                        help="ciphertexts per streamed part (0: send each layer as one package)")
    parser.add_argument("--features-only", action="store_true",
                        help="skip the classifier (do not load it)")
    parser.add_argument("--reference", help="reference.npz from export_client: check the outputs")
    parser.add_argument("--features-out", help="save the decrypted features (.npy)")
    parser.add_argument("--report", help="write timings and memory as JSON")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    log = None if args.quiet else (lambda s: print(s, flush=True))

    tracker = PeakTracker()
    rss_start = rss_bytes()
    model = load_client_model(args.model, load_head=not args.features_only)
    layers = model["layers"]
    plan = ComputationPlan.from_dict(model["plan"])
    ring_dim = args.ring_dim or int(model["metadata"].get("ring_dim", 16384))
    images = load_images(args.images, model["image"])

    t0 = time.perf_counter()
    client = HEMMClient(HEParams(ring_dim=ring_dim, plain_modulus=int(model["plain_modulus"]),
                                 security=args.security))
    keygen_s = time.perf_counter() - t0
    with tempfile.TemporaryDirectory(prefix="deploy-keys-") as key_dir:
        hello = Hello.from_client(client, key_dir)
    setup_peak = tracker.phase()
    rss_setup = rss_bytes()

    config = NetworkConfig(args.host, args.port)
    features, logits, layer_rows, totals, head_peaks = [], [], [], [], []
    for i in range(len(images)):
        if log:
            log(f"image {i}")
        t0 = time.perf_counter()
        feats, rows = encrypted_features(client, hello, plan, layers, images[i:i + 1], config,
                                         tracker, args.batch_cts, log)
        he_s = time.perf_counter() - t0
        for row in rows:
            row["image"] = i
        layer_rows += rows
        features.append(feats)
        head_s = 0.0
        if model["head"] is not None:
            t0 = time.perf_counter()
            out = ops.run_head(model["head"], feats)
            head_s = time.perf_counter() - t0
            head_peaks.append(tracker.phase())
            logits.append(out)
            if log:
                log(f"  -> class {int(out.argmax())}  (HE {he_s:.1f}s, classifier {head_s:.2f}s)")
        totals.append({"image": i, "he_s": he_s, "head_s": head_s})
    tracker.phase()

    features = np.concatenate(features)
    logits = np.concatenate(logits) if logits else None
    if args.features_out:
        np.save(args.features_out, features)
    report = {
        "pid": os.getpid(), "batch_cts": args.batch_cts, "keygen_s": keygen_s,
        "rss_bare_bytes": RSS_BARE, "rss_start_bytes": rss_start,
        "rss_after_setup_bytes": rss_setup, "setup_peak_rss_bytes": setup_peak,
        "head_peak_rss_bytes": max(head_peaks) if head_peaks else None,
        "peak_rss_bytes": tracker.overall, "per_layer_peaks": tracker.per_phase,
        "predictions": None if logits is None else logits.argmax(1).tolist(),
        "images": totals, "layers": layer_rows,
    }

    status = 0
    if args.reference:
        ref = np.load(args.reference, allow_pickle=False)
        n = len(features)
        check = {"features_exact": bool(np.array_equal(features, ref["features"][:n])),
                 "max_abs_feature_diff": float(np.abs(features - ref["features"][:n]).max())}
        if logits is not None:
            check["max_abs_logit_diff"] = float(np.abs(logits - ref["logits"][:n]).max())
            check["argmax_agrees_torch"] = float((logits.argmax(1) == ref["logits"][:n].argmax(1)).mean())
            check["argmax_agrees_fp32"] = float(
                (logits.argmax(1) == ref["logits_fp32"][:n].argmax(1)).mean())
        report["check"] = check
        print("check vs torch:", json.dumps(check))
        status = 0 if check["features_exact"] else 1
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    print(f"peak RSS {tracker.overall / 2**20:.0f} MiB (after imports {rss_start / 2**20:.0f} MiB, "
          f"bare interpreter {RSS_BARE / 2**20:.0f} MiB)")
    return status


if __name__ == "__main__":
    sys.exit(main())
