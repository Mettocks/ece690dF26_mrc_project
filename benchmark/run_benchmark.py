"""End-to-end encrypted-inference benchmark of the baseline and pruned VGG16 models.

    python -m benchmark.run_benchmark --data-root /path/to/cifar-100
    python -m benchmark.run_benchmark --models chan_sens_heavy hepex_r0.5_rows0.25 --images 3
    python -m benchmark.run_benchmark --data fake --image-size 64      # quick pipeline check

For every model in benchmark/models.py (checkpoints under --models-root,
default <repo>/models, which is git-ignored), this:

1. loads the checkpoint, calibrates and encodes it for BFV, drops the all-zero
   rows of each W' and builds the ComputationPlan (benchmark/prepare.py);
2. starts the HE server (benchmark/bench_server.py, scripts/start_server.py's
   InferenceServer on OpenFHE) as its own process;
3. runs the client (benchmark/bench_client.py) as another process, which
   encrypts every conv layer's im2col input, sends it over TCP, and decrypts
   and post-processes the result, for each benchmark image;
4. checks the decrypted features against the plaintext integer model
   (src.model.quantize.run_features_int) and the classifier's prediction
   against the label, and writes the timings and memory figures.

Results go to --out (default runs/benchmark/<timestamp>/, git-ignored):
summary.csv / summary.json (one row per model), layers.csv (one row per model,
image and layer) and each model's raw client/server reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from benchmark import models as registry  # noqa: E402
from benchmark.prepare import load_images, prepare  # noqa: E402
from src.model.quantize import run_features_int  # noqa: E402

MiB = 2 ** 20
CLIENT_TIMES = ("im2col_s", "he_encode_s", "encrypt_s", "pack_s", "round_trip_s", "decrypt_s",
                "post_s")


def _wait_for_file(path: Path, process: subprocess.Popen, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode} before listening; "
                               f"see {path.parent / 'server.log'}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"server did not start within {timeout:.0f}s")
        time.sleep(0.1)
    return path.read_text()


def run_processes(work: Path, n_images: int, args) -> tuple[dict, dict]:
    """Start the server, run the client against it, return (client report, server report)."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    port_file = work / "port.txt"
    port_file.unlink(missing_ok=True)
    server_cmd = [sys.executable, "-m", "benchmark.bench_server", "--bundle", str(work / "server.pt"),
                  "--inferences", str(n_images), "--port-file", str(port_file),
                  "--report", str(work / "server.json"), "-v"]
    if args.preencode:
        server_cmd.append("--preencode")
    server_cmd += ["--max-weight-gib", str(args.server_weight_gib)]
    client_env = dict(env)
    if args.client_threads:
        client_env["OMP_NUM_THREADS"] = str(args.client_threads)
    with open(work / "server.log", "w") as server_log:
        server = subprocess.Popen(server_cmd, cwd=REPO_ROOT, env=env, stdout=server_log,
                                  stderr=subprocess.STDOUT)
        try:
            port = _wait_for_file(port_file, server, timeout=600)
            client_cmd = [sys.executable, "-m", "benchmark.bench_client",
                          "--bundle", str(work / "client.pt"), "--images", str(work / "images.pt"),
                          "--port", port, "--report", str(work / "client.json"),
                          "--features", str(work / "features.pt"),
                          "--ring-dim", str(args.ring_dim), "--security", args.security,
                          "--threads", str(args.client_threads),
                          "--batch-cts", str(args.batch_cts)]
            with open(work / "client.log", "w") as client_log:
                code = subprocess.run(client_cmd, cwd=REPO_ROOT, env=client_env, stdout=client_log,
                                      stderr=subprocess.STDOUT, timeout=args.timeout).returncode
            if code != 0:
                raise RuntimeError(f"client exited with code {code}; see {work / 'client.log'} "
                                   f"and {work / 'server.log'}")
            if server.wait(timeout=120) != 0:
                raise RuntimeError(f"server exited with code {server.returncode}; "
                                   f"see {work / 'server.log'}")
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
    return (json.loads((work / "client.json").read_text()),
            json.loads((work / "server.json").read_text()))


def summarize(prep: dict, client: dict, server: dict, check: dict, n_images: int) -> tuple[dict, list]:
    """One summary row (means per image) and the per-layer rows with server times joined in."""
    server_times = {}
    for event in server["events"]:
        if event["layer"] is None:
            continue
        key = (event["inference"], event["layer"])
        server_times.setdefault(key, {"encode_weights": 0.0, "multiply": 0.0})
        server_times[key][event["op"]] += event["seconds"]

    layer_rows = []
    for row in client["layers"]:
        st = server_times.get((row["image"], row["name"]), {"encode_weights": 0.0, "multiply": 0.0})
        server_s = st["encode_weights"] + st["multiply"]
        layer_rows.append({"model": prep["name"], **row,
                           "server_encode_weights_s": st["encode_weights"],
                           "server_multiply_s": st["multiply"], "server_s": server_s,
                           "transfer_other_s": row["round_trip_s"] - server_s,
                           "peak_rss_mib": row["peak_rss_bytes"] / MiB})

    def per_image(key):
        return sum(r[key] for r in layer_rows) / n_images

    sessions = client["sessions"]
    row = {
        "model": prep["name"], "image_size": prep["image_size"], "images": n_images,
        "plain_modulus": prep["plain_modulus"], "fits_plain_modulus": prep["fits_plain_modulus"],
        **prep["counts"],
        "input_cts_sent": sum(r["input_cts"] for r in client["layers"]) // n_images,
        "result_cts_received": sum(r["result_cts"] for r in client["layers"]) // n_images,
        "client_quantize_s": sum(s["quantize_s"] for s in sessions) / n_images,
        **{f"client_{key}": per_image(key) for key in CLIENT_TIMES},
        "client_encode_encrypt_s": per_image("im2col_s") + per_image("he_encode_s") +
        per_image("encrypt_s") + per_image("pack_s"),
        "server_encode_weights_s": per_image("server_encode_weights_s"),
        "server_multiply_s": per_image("server_multiply_s"),
        "server_s": per_image("server_s"),
        "transfer_other_s": per_image("transfer_other_s"),
        "end_to_end_s": sum(s["total_s"] for s in sessions) / n_images,
        "upload_mib": sum(s["bytes_sent"] for s in sessions) / n_images / MiB,
        "download_mib": sum(s["bytes_received"] for s in sessions) / n_images / MiB,
        "client_keygen_s": client["keygen_s"],
        "client_rss_bare_mib": client["rss_bare_bytes"] / MiB,
        "client_rss_after_imports_mib": client["rss_start_bytes"] / MiB,
        "client_rss_after_setup_mib": client["rss_after_setup_bytes"] / MiB,
        "client_peak_rss_mib": client["peak_rss_bytes"] / MiB,
        "client_peak_above_imports_mib": (client["peak_rss_bytes"] - client["rss_start_bytes"]) / MiB,
        "batch_cts": client.get("batch_cts", 0),
        "largest_layer_input_mib": max(r["input_package_bytes"] for r in client["layers"]) / MiB,
        "largest_part_mib": max(r["largest_part_bytes"] for r in client["layers"]) / MiB,
        "client_peak_layer": max(layer_rows, key=lambda r: r["peak_rss_bytes"])["name"]
        if client["per_layer_peaks"] else "",
        "server_peak_rss_mib": server["peak_rss_bytes"] / MiB,
        **check,
    }
    return row, layer_rows


@torch.no_grad()
def check_outputs(prep: dict, x: torch.Tensor, labels: torch.Tensor, features: torch.Tensor) -> dict:
    """Decrypted features vs the plaintext integer model; predictions vs labels."""
    reference = run_features_int(prep["encoded"], x, simulate_he=True)
    model = prep["model"]

    def classify(f):
        return model.classifier(torch.flatten(model.avgpool(f.float()), 1)).argmax(1)

    pred_he, pred_fp32 = classify(features), model(x).argmax(1)
    labelled = labels >= 0
    out = {"he_matches_plaintext_int": bool(torch.equal(features, reference)),
           "max_abs_feature_diff": float((features - reference).abs().max()),
           "he_pred": pred_he.tolist(), "fp32_pred": pred_fp32.tolist(), "labels": labels.tolist(),
           "he_agrees_fp32": float((pred_he == pred_fp32).float().mean())}
    if labelled.any():
        out["he_top1"] = float((pred_he[labelled] == labels[labelled]).float().mean())
        out["fp32_top1"] = float((pred_fp32[labelled] == labels[labelled]).float().mean())
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def print_table(rows: list[dict], budget_mib: float) -> None:
    print(f"{'model':<20} {'in cts':>7} {'enc+encr s':>10} {'server s':>9} {'e2e s':>8} "
          f"{'up MiB':>8} {'client peak MiB':>15} {'(HE part)':>9} {'exact':>6}")
    for r in rows:
        flag = "" if r["client_peak_rss_mib"] <= budget_mib else f"  over the {budget_mib:.0f} MiB target"
        print(f"{r['model']:<20} {r['input_cts_sent']:>7} {r['client_encode_encrypt_s']:>10.2f} "
              f"{r['server_s']:>9.2f} {r['end_to_end_s']:>8.2f} {r['upload_mib']:>8.0f} "
              f"{r['client_peak_rss_mib']:>15.0f} {r['client_peak_above_imports_mib']:>9.0f} "
              f"{r['he_matches_plaintext_int']!s:>6}{flag}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-root", help="default: $MODELS_ROOT or <repo>/models")
    parser.add_argument("--models", nargs="*", help="names from benchmark/models.py (default: all)")
    parser.add_argument("--data", choices=("cifar100", "fake"), default="cifar100")
    parser.add_argument("--data-root", default=os.environ.get("CIFAR100_ROOT"),
                        help="folder holding cifar-100-python/ (or $CIFAR100_ROOT)")
    parser.add_argument("--images", type=int, default=1, help="test images per model")
    parser.add_argument("--calib-samples", type=int, default=256,
                        help="training images for activation calibration")
    parser.add_argument("--image-size", type=int, default=0,
                        help="input size (0: from the checkpoint config, else 224)")
    parser.add_argument("--ring-dim", type=int, default=16384)
    parser.add_argument("--security", default="128_classic",
                        help="'none' only for quick tests with a small --ring-dim")
    parser.add_argument("--t-bits", type=int, default=30, help="plaintext modulus ~ 2**t_bits")
    parser.add_argument("--keep-zero-rows", action="store_true",
                        help="encrypt every column of X', even ones that meet an all-zero row of W'")
    parser.add_argument("--preencode", action="store_true",
                        help="server encodes all weights at handshake (start_server --preencode)")
    parser.add_argument("--batch-cts", type=int, default=128,
                        help="stream each layer's input in parts of about this many ciphertexts "
                             "(512 KiB each at N = 16384); 0 sends each layer as one package")
    parser.add_argument("--server-weight-gib", type=float, default=2,
                        help="server encodes at most this much of a layer's weight plaintexts at "
                             "a time (blocks of W' rows; 0 = whole layer, as start_server.py)")
    parser.add_argument("--client-threads", type=int, default=0,
                        help="limit the client's torch / OpenMP threads (e.g. 4 for the ZU3's A53s)")
    parser.add_argument("--memory-budget-mib", type=float, default=1024,
                        help="client peak RSS target to flag in the table (default 1 GiB)")
    parser.add_argument("--timeout", type=float, default=6 * 3600, help="seconds per client run")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="device for calibration only")
    parser.add_argument("--out", help="output directory (default runs/benchmark/<timestamp>)")
    args = parser.parse_args(argv)

    entries = registry.select(args.models)
    try:
        paths = registry.resolve(entries, registry.models_root(args.models_root))
    except registry.ModelsNotFound as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    out = Path(args.out or REPO_ROOT / "runs" / "benchmark" / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"results -> {out}")

    summary, all_layers, failed = [], [], []
    data_cache = {}
    for entry in entries:
        print(f"\n=== {entry.name}: {paths[entry.name]}")
        work = out / entry.name
        work.mkdir(exist_ok=True)

        # Images depend on the input size, which comes from the checkpoint.
        from benchmark.prepare import checkpoint_image_size, load_model
        _, _, config = load_model(paths[entry.name])
        size = args.image_size or checkpoint_image_size(config)
        if size not in data_cache:
            data_cache[size] = load_images(args.data, args.data_root, size, args.calib_samples,
                                           args.images)
        calib, x, labels, data_desc = data_cache[size]

        t0 = time.perf_counter()
        prep = prepare(entry.name, paths[entry.name], calib, size, args.ring_dim, args.t_bits,
                       skip_zero_rows=not args.keep_zero_rows, device=args.device)
        print(f"  prepared in {time.perf_counter() - t0:.1f}s: {size}px, t = {prep['plain_modulus']}, "
              f"{prep['counts']['plan_input_cts']:,} input ciphertexts per image "
              f"(he_cost: {prep['counts']['he_cost_input_cts']:,})")
        if not prep["fits_plain_modulus"]:
            print("  warning: the guaranteed accumulator bound exceeds t/2; results may wrap")
        torch.save(prep["server_bundle"], work / "server.pt")
        torch.save(prep["client_bundle"], work / "client.pt")
        torch.save(x, work / "images.pt")
        (work / "plan.json").write_text(json.dumps(prep["plan"].to_dict(), indent=2))

        try:
            client, server = run_processes(work, len(x), args)
        except Exception as error:                     # keep going with the other models
            print(f"  FAILED: {error}")
            failed.append({"model": entry.name, "error": str(error)})
            continue
        features = torch.load(work / "features.pt", weights_only=True)
        check = check_outputs(prep, x, labels, features)
        row, layer_rows = summarize(prep, client, server, check, len(x))
        row.update(method=entry.method, checkpoint=str(paths[entry.name]), data=data_desc)
        summary.append(row)
        all_layers += layer_rows
        print(f"  encode+encrypt {row['client_encode_encrypt_s']:.2f}s, server {row['server_s']:.2f}s, "
              f"end to end {row['end_to_end_s']:.2f}s, client peak {row['client_peak_rss_mib']:.0f} MiB "
              f"(at {row['client_peak_layer']}), HE == plaintext int: {row['he_matches_plaintext_int']}")
        for name in ("server.pt", "client.pt"):
            (work / name).unlink()                       # large and reproducible

        write_csv(out / "summary.csv", summary)
        write_csv(out / "layers.csv", all_layers)
        (out / "summary.json").write_text(json.dumps(
            {"settings": {k: v for k, v in vars(args).items()}, "models": summary,
             "failed": failed}, indent=2))

    print()
    if summary:
        print_table(summary, args.memory_budget_mib)
    for f in failed:
        print(f"{f['model']}: failed (see its client.log / server.log; an out-of-memory kill "
              "shows up as a closed connection)")
    print(f"\nwrote {out / 'summary.csv'} and {out / 'layers.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
