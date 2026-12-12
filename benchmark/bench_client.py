"""Benchmark client process: one encrypted inference per image, timed step by step.

    python -m benchmark.bench_client --bundle client.pt --images images.pt \
        --port 50690 --report client.json --features features.pt

The client holds the BFV secret key and does, for every conv layer, what the
real (embedded) client would:

    im2col of the current int activation, keeping only the columns of X' that
    meet a nonzero row of W', one block of about --batch-cts ciphertexts at a time -> "im2col_s"
    BFV batch encoding (MakePackedPlaintext)             -> "he_encode_s"
    encryption                                            -> "encrypt_s"
    copy of the ciphertext limbs into the package        -> "pack_s"
    send the block (LAYER_INPUT part); after the last block, wait for the
    server product and receive LAYER_RESULT               -> "round_trip_s"
    decryption                                            -> "decrypt_s"
    + bias, ReLU, max-pool, requantize (finish_layer)     -> "post_s"

It reports these per layer and image, with the bytes sent and received and the
peak resident memory of each layer (VmHWM, reset between layers), and saves
the decrypted features output so the driver can check it against the
plaintext integer model. It never loads conv weights or the classifier.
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

from benchmark.memory import PeakTracker, rss_bytes

# Resident memory of the bare interpreter, before torch / OpenFHE are loaded:
# the board client will not necessarily carry PyTorch, so the report separates
# it from what the HE work adds.
RSS_BARE = rss_bytes()

import torch  # noqa: E402

from src.HEMatMul.client.hemm_client import HEMMClient  # noqa: E402
from src.HEMatMul.he_common import HEParams  # noqa: E402
from src.model.im2col import im2col, matrix_to_feature_map, output_size  # noqa: E402
from src.model.quantize import centered_mod, finish_layer, quantize_input  # noqa: E402
from src.network import NetworkConfig, connect  # noqa: E402
from src.protocol import ClientSession, ComputationPlan, Hello  # noqa: E402

try:
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
except (OSError, AttributeError):
    _malloc_trim = None


def release_memory() -> None:
    """Give freed heap pages back to the OS (glibc), so each layer's peak is its own."""
    if _malloc_trim is not None:
        _malloc_trim(0)


def im2col_columns(x_q, layer, columns):
    """X'[:, columns] as a contiguous int64 NumPy matrix, without building all of X'.

    Column k of X' is input channel k // (kh*kw), so only the channels the
    requested columns touch are unfolded.
    """
    taps = layer["kernel_size"][0] * layer["kernel_size"][1]
    lo, hi = int(columns[0]) // taps, int(columns[-1]) // taps + 1
    patches = im2col(x_q[:, lo:hi], layer["kernel_size"], layer["stride"], layer["padding"],
                     layer["dilation"])[0]                              # [M, (hi-lo)*taps]
    return patches[:, columns - lo * taps].numpy()


def run_image(client, hello, plan, layers, x, config, tracker, image_index, batch_cts=0):
    """One encrypted inference. Returns (features, per-layer records, session record).

    batch_cts > 0 streams each layer's X' in blocks of about that many
    ciphertexts (batch_cts // chunks columns, at least one;
    ClientSession.run_layer_streamed); 0 sends each layer as one package.
    """
    rows = []
    t = client.plain_modulus
    t_start = time.perf_counter()
    with connect(config, retries=100, retry_delay=0.1) as conn:
        session = ClientSession(conn)
        t0 = time.perf_counter()
        session.start(hello, plan)
        handshake_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        x_q = quantize_input({"layers": layers}, x)                    # [1, C, H, W] int64
        quantize_s = time.perf_counter() - t0
        tracker.phase()
        for i, (spec, layer) in enumerate(zip(plan.layers, layers)):
            sent0, recv0 = conn.bytes_sent, conn.bytes_received
            out_hw = output_size(x_q.shape[-2], x_q.shape[-1], layer["kernel_size"],
                                 layer["stride"], layer["padding"], layer["dilation"])
            stats = {"im2col_s": 0.0, "encode_s": 0.0, "encrypt_s": 0.0, "pack_s": 0.0,
                     "call_s": 0.0, "cts": 0, "bytes": 0, "largest_part_bytes": 0, "parts": 0}

            def encrypt_columns(start, stop, x_q=x_q, layer=layer, spec=spec, stats=stats):
                t0 = time.perf_counter()
                X = im2col_columns(x_q, layer, layer["kept_rows"][start:stop])
                t1 = time.perf_counter()
                package, timings = client.encrypt_timed(X, copy_pack=spec.copy_pack)
                del X
                stats["im2col_s"] += t1 - t0
                stats["call_s"] += time.perf_counter() - t1
                for key in ("encode_s", "encrypt_s", "pack_s"):
                    stats[key] += timings[key]
                stats["cts"] += package.num_objects
                stats["bytes"] += package.data.nbytes
                stats["largest_part_bytes"] = max(stats["largest_part_bytes"], package.data.nbytes)
                stats["parts"] += 1
                return package

            t0 = time.perf_counter()
            if batch_cts:
                columns = max(1, batch_cts // spec.chunks(client.ring_dim))
                result = session.run_layer_streamed(encrypt_columns, columns)
            else:
                result = session.run_layer(encrypt_columns(0, spec.n))
            input_cts, input_bytes = stats["cts"], stats["bytes"]
            t3 = time.perf_counter()
            t1, t2 = t0 + stats["im2col_s"], t0 + stats["im2col_s"] + stats["call_s"]
            timings = stats
            t3 = time.perf_counter()
            Y = torch.from_numpy(client.decrypt(result))              # [M, C], centered mod t
            result_cts, result_bytes = result.num_objects, result.data.nbytes
            del result
            t4 = time.perf_counter()
            acc = centered_mod(Y.unsqueeze(0) + layer["bias_q"], t)
            acc = matrix_to_feature_map(acc, out_hw)
            x_q = finish_layer(layer, acc, last=i + 1 == len(layers))
            t5 = time.perf_counter()
            del Y, acc
            rows.append({
                "image": image_index, "layer": spec.index, "name": spec.name,
                "m": spec.m, "n": spec.n, "k": spec.k, "copy_pack": spec.copy_pack,
                "input_cts": input_cts, "result_cts": result_cts,
                "input_package_bytes": input_bytes, "result_package_bytes": result_bytes,
                "input_parts": stats["parts"], "largest_part_bytes": stats["largest_part_bytes"],
                "im2col_s": t1 - t0, "he_encode_s": timings["encode_s"],
                "encrypt_s": timings["encrypt_s"], "pack_s": timings["pack_s"],
                "encrypt_call_s": t2 - t1, "round_trip_s": t3 - t2, "decrypt_s": t4 - t3,
                "post_s": t5 - t4,
                "bytes_sent": conn.bytes_sent - sent0, "bytes_received": conn.bytes_received - recv0,
                "peak_rss_bytes": tracker.phase(),
            })
            r = rows[-1]
            print(f"image {image_index} {spec.name:<12} {input_cts:>5} cts  encode+encrypt "
                  f"{r['im2col_s'] + r['encrypt_call_s']:7.2f}s  round trip {r['round_trip_s']:7.2f}s  "
                  f"peak {r['peak_rss_bytes'] / 2**20:7.0f} MiB", flush=True)
            release_memory()
        session.finish()
        session_rec = {"image": image_index, "handshake_s": handshake_s, "quantize_s": quantize_s,
                       "total_s": time.perf_counter() - t_start,
                       "bytes_sent": conn.bytes_sent, "bytes_received": conn.bytes_received}
    return x_q, rows, session_rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, help="client bundle from run_benchmark")
    parser.add_argument("--images", required=True, help="tensor file of normalized images [B,3,H,W]")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--features", required=True, help="where to save the decrypted features")
    parser.add_argument("--ring-dim", type=int, default=16384)
    parser.add_argument("--security", default="128_classic")
    parser.add_argument("--threads", type=int, default=0, help="torch threads (0 = default)")
    parser.add_argument("--batch-cts", type=int, default=128,
                        help="ciphertexts per streamed part (0: send each layer as one package)")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    tracker = PeakTracker()
    rss_start = rss_bytes()                     # after imports
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
    images = torch.load(args.images, map_location="cpu", weights_only=True)
    layers = bundle["layers"]
    plan = ComputationPlan.from_dict(bundle["plan"])

    t0 = time.perf_counter()
    client = HEMMClient(HEParams(ring_dim=args.ring_dim, plain_modulus=int(bundle["plain_modulus"]),
                                 security=args.security))
    keygen_s = time.perf_counter() - t0
    with tempfile.TemporaryDirectory(prefix="bench-keys-") as key_dir:
        t0 = time.perf_counter()
        hello = Hello.from_client(client, key_dir)
        export_s = time.perf_counter() - t0
    setup_peak = tracker.phase()
    rss_setup = rss_bytes()

    config = NetworkConfig(args.host, args.port)
    layer_rows, sessions, features = [], [], []
    for i in range(len(images)):
        feats, rows, session = run_image(client, hello, plan, layers, images[i:i + 1], config,
                                         tracker, i, args.batch_cts)
        features.append(feats)
        layer_rows += rows
        sessions.append(session)
    tracker.phase()

    torch.save(torch.cat(features), args.features)
    report = {
        "pid": os.getpid(), "threads": torch.get_num_threads(), "batch_cts": args.batch_cts,
        "keygen_s": keygen_s, "key_export_s": export_s,
        "rss_bare_bytes": RSS_BARE, "rss_start_bytes": rss_start, "rss_after_setup_bytes": rss_setup,
        "setup_peak_rss_bytes": setup_peak, "peak_rss_bytes": tracker.overall,
        "per_layer_peaks": tracker.per_phase,
        "layers": layer_rows, "sessions": sessions,
    }
    Path(args.report).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
