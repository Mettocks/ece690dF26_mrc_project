"""Run the torch benchmark client and the NumPy deployment client on one export, side by side.

    python -m deploy.compare --export runs/deploy/chan_sens_heavy [--images 1] [--batch-cts 128]

For an export folder from deploy/export_client.py, this starts the server
(benchmark/bench_server.py on <export>/server.pt) and runs, each in its own
process against a fresh server, first benchmark/bench_client.py (torch) and
then deploy/client.py (NumPy). It checks that both decrypt exactly the
features of the torch integer path, that the NumPy logits agree with the
torch ones, and prints the peak RSS of both, which is the memory the
deployment client saves. Results go to <export>/compare/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MiB = 2 ** 20


def _serve(export: Path, work: Path, n_images: int, server_weight_gib: float):
    port_file = work / "port.txt"
    port_file.unlink(missing_ok=True)
    log = open(work / "server.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "benchmark.bench_server", "--bundle", str(export / "server.pt"),
         "--inferences", str(n_images), "--port-file", str(port_file),
         "--report", str(work / "server.json"), "--max-weight-gib", str(server_weight_gib)],
        cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, env=_env())
    deadline = time.monotonic() + 600
    while not port_file.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError(f"server did not start; see {work / 'server.log'}")
        time.sleep(0.1)
    return proc, log, port_file.read_text().strip()


def _env(threads=0):
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    if threads:
        env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = str(threads)
    return env


def run_client(name: str, cmd: list, export: Path, out: Path, n_images: int, args) -> dict:
    work = out / name
    work.mkdir(parents=True, exist_ok=True)
    server, server_log, port = _serve(export, work, n_images, args.server_weight_gib)
    try:
        full = [*cmd, "--port", port]
        if args.memory_max:   # enforce the board's cap the way it would be enforced there
            full = ["systemd-run", "--user", "--scope", "-p", f"MemoryMax={args.memory_max}", *full]
        with open(work / "client.log", "w") as log:
            code = subprocess.run(full, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env=_env(args.threads), timeout=args.timeout).returncode
        if code != 0:
            raise RuntimeError(f"{name} client exited with code {code}; see {work / 'client.log'}")
        server.wait(timeout=120)
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
        server_log.close()
    return json.loads((work / "client.json").read_text())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True, help="folder written by deploy/export_client.py")
    parser.add_argument("--images", type=int, default=1, help="how many of the exported images")
    parser.add_argument("--batch-cts", type=int, default=128)
    parser.add_argument("--ring-dim", type=int, default=0, help="0: from the export")
    parser.add_argument("--security", default="128_classic")
    parser.add_argument("--threads", type=int, default=0, help="OMP/BLAS threads for the clients")
    parser.add_argument("--server-weight-gib", type=float, default=2)
    parser.add_argument("--memory-max", help="run each client under systemd-run MemoryMax=...")
    parser.add_argument("--skip-torch", action="store_true", help="run only the NumPy client")
    parser.add_argument("--timeout", type=float, default=6 * 3600)
    args = parser.parse_args(argv)

    export = Path(args.export).resolve()
    out = export / "compare"
    out.mkdir(exist_ok=True)
    meta = json.loads((export / "client" / "manifest.json").read_text())["metadata"]
    ring_dim = args.ring_dim or meta["ring_dim"]
    all_images = np.load(export / "images.npy")
    n = min(args.images, len(all_images))
    np.save(out / "images.npy", all_images[:n])
    common = ["--ring-dim", str(ring_dim), "--security", args.security,
              "--batch-cts", str(args.batch_cts)]

    results = {}
    if not args.skip_torch:
        import torch                                  # only to slice images.pt for bench_client
        torch.save(torch.load(export / "images.pt", weights_only=True)[:n], out / "images.pt")
        bench = [sys.executable, "-m", "benchmark.bench_client", "--bundle", str(export / "client.pt"),
                 "--images", str(out / "images.pt"), "--report", str(out / "torch" / "client.json"),
                 "--features", str(out / "torch" / "features.pt"), *common]
        if args.threads:
            bench += ["--threads", str(args.threads)]
        results["torch"] = run_client("torch", bench, export, out, n, args)
        feats = torch.load(out / "torch" / "features.pt", weights_only=True).numpy()
        ref = np.load(export / "reference.npz")["features"][:n]
        results["torch"]["check"] = {"features_exact": bool(np.array_equal(feats, ref))}
    deploy = [sys.executable, "-m", "deploy.client", "--model", str(export / "client"),
              "--images", str(out / "images.npy"), "--reference", str(export / "reference.npz"),
              "--report", str(out / "numpy" / "client.json"), *common]
    results["numpy"] = run_client("numpy", deploy, export, out, n, args)

    print(f"\n{meta['name']}: {n} image(s), batch_cts {args.batch_cts}")
    print(f"{'client':<8} {'after imports MiB':>17} {'HE peak MiB':>12} {'peak MiB':>9} "
          f"{'peak above imports':>19} {'features exact':>15}")
    rows = {}
    for name, r in results.items():
        rows[name] = {"rss_after_imports_mib": r["rss_start_bytes"] / MiB,
                      "he_peak_rss_mib": max(l["peak_rss_bytes"] for l in r["layers"]) / MiB,
                      "peak_rss_mib": r["peak_rss_bytes"] / MiB,
                      "peak_above_imports_mib": (r["peak_rss_bytes"] - r["rss_start_bytes"]) / MiB,
                      **r.get("check", {})}
        if name == "numpy" and r.get("head_peak_rss_bytes"):
            rows[name]["classifier_peak_mib"] = r["head_peak_rss_bytes"] / MiB
        print(f"{name:<8} {rows[name]['rss_after_imports_mib']:>17.0f} "
              f"{rows[name]['he_peak_rss_mib']:>12.0f} {rows[name]['peak_rss_mib']:>9.0f} {rows[name]['peak_above_imports_mib']:>19.0f} "
              f"{rows[name].get('features_exact')!s:>15}")
    if "torch" in rows:
        saved = rows["torch"]["peak_rss_mib"] - rows["numpy"]["peak_rss_mib"]
        print(f"peak RSS saved by the NumPy client: {saved:.0f} MiB "
              f"({saved / rows['torch']['peak_rss_mib']:.0%}); the torch client stops at the "
              "features, the NumPy one also runs the classifier")
        if "classifier_peak_mib" in rows["numpy"]:
            print(f"NumPy client peak while running the classifier: "
                  f"{rows['numpy']['classifier_peak_mib']:.0f} MiB")
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    ok = all(r.get("features_exact") for r in rows.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
