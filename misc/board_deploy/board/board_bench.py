"""The board's run_benchmark: every model, one after another, against one HE server.

On the board (the bundle's <root>/run_benchmark.sh calls this):

    run_benchmark.sh                                  # every model in <root>/models, all their images
    run_benchmark.sh vgg16_chanprun_heavy vgg16_hunter_rows_40 --images 2

Anywhere with NumPy (e.g. the build PC, after copying both sides' outputs):

    python board_bench.py summarize <run dir> --server-reports <he_server --report-dir>

The server is misc/board_deploy/he_server.py on the GPU machine, which serves
every export until stopped. `run` starts deploy.client once per model (a fresh
process each, so peak memory is per model), under /usr/bin/time -v when
available, and writes to <root>/results/bench-<timestamp>/:

    <model>/client.json   deploy.client's report (per-layer timings, bytes, peak RSS, check vs torch)
    <model>/client.log    its output
    <model>/time.txt      /usr/bin/time -v
    summary.csv / summary.json / layers.csv

The CSVs follow benchmark/run_benchmark.py's names where the quantity is the
same (per-image means: client_encode_encrypt_s, end_to_end_s, upload_mib,
client_peak_rss_mib, ...). The board client measures a layer from its first
encryption to its decrypted output; client_wait_s is the part of that spent
neither encrypting nor decrypting (sending, the server, receiving). With
--server-reports, the server's encode/multiply times are joined in and
transfer_other_s = client_wait_s - server_s, as in run_benchmark. The join is by
model and order, so use a fresh he_server --report-dir per run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

MiB = 2 ** 20
ROOT = Path(os.environ.get("MRC_ROOT") or Path(__file__).resolve().parents[4])


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def time_v(path: Path) -> dict:
    """Max RSS and wall time from /usr/bin/time -v."""
    out = {}
    if not path.exists():
        return out
    text = path.read_text()
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    if m:
        out["time_max_rss_mib"] = int(m.group(1)) / 1024
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", text)
    if m:
        seconds = 0.0
        for part in m.group(1).split(":"):
            seconds = seconds * 60 + float(part)
        out["process_wall_s"] = seconds
    return out


# ---- run ---------------------------------------------------------------------------

def run(args) -> int:
    import numpy as np

    models_dir = ROOT / "models"
    names = args.models or sorted(p.name for p in models_dir.iterdir()
                                  if (p / "client" / "manifest.json").exists())
    missing = [n for n in names if not (models_dir / n / "client" / "manifest.json").exists()]
    if missing or not names:
        print(f"unknown model(s) {missing}; have {sorted(p.name for p in models_dir.iterdir())}",
              file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else ROOT / "results" / f"bench-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    host = args.host or os.environ.get("MRC_SERVER_HOST", "192.168.3.100")
    port = args.port or int(os.environ.get("MRC_SERVER_PORT", "50690"))
    settings = {"host": host, "port": port, "images": args.images, "batch_cts": args.batch_cts,
                "threads": args.threads, "models": names, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"results -> {out}\nserver  -> {host}:{port}")

    env = dict(os.environ)
    if args.threads:
        env["OMP_NUM_THREADS"] = str(args.threads)
    status = 0
    for name in names:
        model = models_dir / name
        work = out / name
        work.mkdir(exist_ok=True)
        images = model / "images.npy"
        n = len(np.load(images, mmap_mode="r")) if not args.images else args.images
        manifest = json.loads((model / "client" / "manifest.json").read_text())
        (work / "server_model.txt").write_text(str(manifest["plan"].get("model") or name) + "\n")
        # What summarize needs from the export, so the run folder stands on its own.
        (work / "plan.json").write_text(json.dumps(
            {"plan": manifest["plan"], "ring_dim": manifest.get("metadata", {}).get("ring_dim")}) + "\n")
        if (model / "export.json").exists():
            (work / "export.json").write_text((model / "export.json").read_text())
        labels = labels_for(model, n)
        if labels is not None:
            (work / "labels.json").write_text(json.dumps(labels) + "\n")
        if args.images:
            x = np.load(images)[:args.images]
            images = work / "images.npy"
            np.save(images, x)
        cmd = [sys.executable, "-m", "deploy.client", "--model", str(model / "client"),
               "--images", str(images), "--host", host, "--port", str(port),
               "--batch-cts", str(args.batch_cts), "--report", str(work / "client.json")]
        if (model / "reference.npz").exists():
            cmd += ["--reference", str(model / "reference.npz")]
        cmd += args.client_args
        if Path("/usr/bin/time").exists():
            cmd = ["/usr/bin/time", "-v", "-o", str(work / "time.txt")] + cmd
        print(f"\n=== {name}", flush=True)
        t0 = time.perf_counter()
        with open(work / "client.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT / "repo", env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                if not args.quiet:
                    print("  " + line, end="", flush=True)
            code = proc.wait()
        print(f"  exit {code} after {time.perf_counter() - t0:.0f}s", flush=True)
        if code != 0:
            status = 1
        summarize_dir(out, None, quiet=True)            # keep the CSVs current after every model
    return max(status, summarize_dir(out, None))


# ---- summarize ---------------------------------------------------------------------

def load_server_reports(root: Path | None, model: str) -> list[dict]:
    if root is None or not (root / model).is_dir():
        return []
    return [json.loads(p.read_text()) for p in sorted((root / model).glob("inference_*.json"))]


def labels_for(model_dir: Path, n: int):
    """Labels from the run folder (labels.json, written by run) or the export's reference.npz."""
    if (model_dir / "labels.json").exists():
        return json.loads((model_dir / "labels.json").read_text())[:n]
    try:
        import numpy as np
        ref = np.load(model_dir / "reference.npz", allow_pickle=False)
        return [int(v) for v in ref["labels"][:n]]
    except Exception:
        return None


METHOD_KEYWORDS = (("hepex", "hepex"), ("hunter", "hunter"), ("chan", "chan_struct"),
                   ("baseline", "dense"), ("dense", "dense"), ("fp32", "dense"), ("uniform", "uniform"))


def model_dirs(extra) -> list[Path]:
    """Where to look for an export's client/manifest.json and export.json (older run folders)."""
    here = Path(__file__).resolve().parent
    return [Path(d) for d in extra] + [ROOT / "models", here.parent / "out" / "mrc_board" / "models"]


def export_info(work: Path, name: str, dirs: list[Path]) -> tuple[dict | None, dict, int]:
    """(plan dict, export.json dict, ring_dim) from the run folder, else from an export/bundle folder."""
    plan, export, ring = None, {}, 0
    if (work / "plan.json").exists():
        d = json.loads((work / "plan.json").read_text())
        plan, ring = d["plan"], int(d.get("ring_dim") or 0)
    if (work / "export.json").exists():
        export = json.loads((work / "export.json").read_text())
    for d in dirs:
        if plan is not None and export:
            break
        if plan is None and (d / name / "client" / "manifest.json").exists():
            m = json.loads((d / name / "client" / "manifest.json").read_text())
            plan, ring = m["plan"], int(m.get("metadata", {}).get("ring_dim") or 0)
        if not export and (d / name / "export.json").exists():
            export = json.loads((d / name / "export.json").read_text())
    return plan, export, ring or int(export.get("ring_dim") or 16384)


def layer_result_cts(layer: dict, ring_dim: int) -> int:
    """src.protocol.plan.LayerSpec.result_ciphertexts, without importing the repo (stdlib only)."""
    m, k = int(layer["m"]), int(layer["k"])
    copies = ring_dim // m if layer.get("copy_pack") and 0 < m <= ring_dim // 2 else 1
    return -(-k // copies) * -(-m // ring_dim)


def guess_method(name: str, export: dict, methods: dict) -> str:
    if name in methods:
        return methods[name]
    text = f"{name} {export.get('name', '')} {export.get('checkpoint', '')}".lower()
    return next((m for key, m in METHOD_KEYWORDS if key in text), "other")


def summarize_dir(out: Path, server_root: Path | None, quiet: bool = False, dirs=(), methods=None) -> int:
    summary, all_layers = [], []
    dirs, methods = model_dirs(dirs), methods or {}
    for work in sorted(p for p in out.iterdir() if (p / "client.json").exists()):
        name = work.name
        client = json.loads((work / "client.json").read_text())
        n = len(client["images"])
        plan, export, ring_dim = export_info(work, name, dirs)
        result_cts = {}
        if plan is not None:
            result_cts = {layer["name"]: layer_result_cts(layer, ring_dim) for layer in plan["layers"]}
        elif not quiet:
            print(f"{name}: no plan found (give --models-dir); result_cts left out", file=sys.stderr)
        # The server files its reports under the model name in the plan (the export's --name).
        label = (work / "server_model.txt").read_text().strip() if (work / "server_model.txt").exists() else name
        servers = load_server_reports(server_root, label) or load_server_reports(server_root, name)
        if servers and len(servers) != n:
            print(f"{name}: {len(servers)} server reports for {n} images; server times left out "
                  "(use a fresh he_server --report-dir per run)", file=sys.stderr)
            servers = []
        server_layer = {}
        for img, rep in enumerate(servers):
            for e in rep["events"]:
                if e["layer"] is None:
                    continue
                st = server_layer.setdefault((img, e["layer"]), {"encode_weights": 0.0, "multiply": 0.0})
                st[e["op"]] = st.get(e["op"], 0.0) + e["seconds"]

        rows = []
        for r in client["layers"]:
            wait = r["layer_s"] - r["im2col_encrypt_s"] - r["decrypt_post_s"]
            row = {"model": name, "image": r["image"], "layer": r["layer"], "name": r["name"],
                   "input_cts": r["input_cts"], "parts": r["parts"],
                   "im2col_encrypt_s": r["im2col_encrypt_s"], "decrypt_post_s": r["decrypt_post_s"],
                   "client_wait_s": wait, "layer_s": r["layer_s"],
                   "upload_mib": r["bytes_sent"] / MiB, "download_mib": r["bytes_received"] / MiB,
                   # What went over the wire for this layer: the packages plus a few small frames.
                   "input_package_bytes": r["bytes_sent"], "result_package_bytes": r["bytes_received"],
                   "largest_part_bytes": r["bytes_sent"] / max(r["parts"], 1),
                   "peak_rss_mib": r.get("peak_rss_bytes", 0) / MiB}
            if r["name"] in result_cts:
                row["result_cts"] = result_cts[r["name"]]
            if servers:
                st = server_layer.get((r["image"], r["name"]), {"encode_weights": 0.0, "multiply": 0.0})
                row.update(server_encode_weights_s=st["encode_weights"], server_multiply_s=st["multiply"],
                           server_s=st["encode_weights"] + st["multiply"])
                row["transfer_other_s"] = wait - row["server_s"]
            rows.append(row)

        def per_image(key):
            return sum(r[key] for r in rows) / n

        check = client.get("check", {})
        preds, labels = client.get("predictions"), labels_for(work, n)
        counts = export.get("counts", {})
        s = {"model": name, "method": guess_method(name, export, methods), "images": n,
             "ring_dim": ring_dim,
             **{k: counts[k] for k in ("he_cost_ct_pt_mults", "conv_params", "conv_nonzero") if k in counts},
             "input_cts_sent": sum(r["input_cts"] for r in rows) // n,
             "result_cts_received": (sum(r.get("result_cts", 0) for r in rows) // n) if result_cts else None,
             "client_encode_encrypt_s": per_image("im2col_encrypt_s"),
             "client_decrypt_post_s": per_image("decrypt_post_s"),
             "client_wait_s": per_image("client_wait_s"),
             "client_head_s": sum(i["head_s"] for i in client["images"]) / n,
             "end_to_end_s": sum(i["he_s"] for i in client["images"]) / n,
             "upload_mib": per_image("upload_mib"), "download_mib": per_image("download_mib"),
             "client_keygen_s": client["keygen_s"],
             "client_rss_bare_mib": client["rss_bare_bytes"] / MiB,
             "client_rss_after_imports_mib": client["rss_start_bytes"] / MiB,
             "client_rss_after_setup_mib": client["rss_after_setup_bytes"] / MiB,
             "client_peak_rss_mib": client["peak_rss_bytes"] / MiB,
             "client_peak_above_imports_mib": (client["peak_rss_bytes"] - client["rss_start_bytes"]) / MiB,
             "client_peak_layer": max(rows, key=lambda r: r["peak_rss_mib"])["name"] if rows else "",
             "head_peak_rss_mib": (client.get("head_peak_rss_bytes") or 0) / MiB,
             "batch_cts": client.get("batch_cts", 0),
             **time_v(work / "time.txt")}
        s["largest_layer_input_mib"] = max(r["upload_mib"] for r in rows) if rows else 0.0
        s["checkpoint"] = export.get("checkpoint")
        if servers:
            s.update(server_encode_weights_s=per_image("server_encode_weights_s"),
                     server_multiply_s=per_image("server_multiply_s"), server_s=per_image("server_s"),
                     transfer_other_s=per_image("transfer_other_s"),
                     server_peak_rss_mib=max(r["peak_rss_bytes"] for r in servers) / MiB)
        else:   # keep the columns, so tools written for run_benchmark's CSVs still find them
            s.update(server_encode_weights_s=None, server_multiply_s=None, server_s=None,
                     transfer_other_s=None, server_peak_rss_mib=None)
        s["he_matches_plaintext_int"] = check.get("features_exact")
        s["max_abs_feature_diff"] = check.get("max_abs_feature_diff")
        s["he_agrees_fp32"] = check.get("argmax_agrees_fp32")
        s["max_abs_logit_diff"] = check.get("max_abs_logit_diff")
        s["he_pred"], s["labels"] = preds, labels
        if preds is not None and labels is not None:
            pairs = [(p, l) for p, l in zip(preds, labels) if l >= 0]
            if pairs:
                s["he_top1"] = sum(p == l for p, l in pairs) / len(pairs)
        summary.append(s)
        all_layers += rows

    if not summary:
        if not quiet:
            print(f"no client reports under {out}", file=sys.stderr)
        return 1
    write_csv(out / "summary.csv", summary)
    write_csv(out / "layers.csv", all_layers)
    settings = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    (out / "summary.json").write_text(json.dumps({"settings": settings, "models": summary}, indent=2))
    if not quiet:
        print(f"\n{'model':<28} {'in cts':>7} {'enc+encr s':>10} {'wait s':>8} "
              + (f"{'server s':>9} " if any(r.get("server_s") is not None for r in summary) else "")
              + f"{'e2e s':>8} {'up MiB':>8} {'peak MiB':>9} {'exact':>6}")
        for r in summary:
            print(f"{r['model']:<28} {r['input_cts_sent']:>7} {r['client_encode_encrypt_s']:>10.1f} "
                  f"{r['client_wait_s']:>8.1f} "
                  + (f"{(r.get('server_s') if r.get('server_s') is not None else float('nan')):>9.1f} " if any(x.get("server_s") is not None for x in summary) else "")
                  + f"{r['end_to_end_s']:>8.1f} {r['upload_mib']:>8.0f} {r['client_peak_rss_mib']:>9.0f} "
                  f"{r['he_matches_plaintext_int']!s:>6}")
        print(f"\nwrote {out / 'summary.csv'} and {out / 'layers.csv'}")
    return 0 if all(r["he_matches_plaintext_int"] in (True, None) for r in summary) else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "summarize":
        p = argparse.ArgumentParser(prog="board_bench.py summarize")
        p.add_argument("run_dir")
        p.add_argument("--server-reports", help="he_server.py --report-dir for this run")
        p.add_argument("--models-dir", action="append", default=[],
                       help="folder holding the export (or bundle model) folders, for runs made "
                            "before the run folder kept plan.json / export.json")
        p.add_argument("--method", action="append", default=[], metavar="MODEL=METHOD",
                       help="method label for the notebook's colors (default: guessed from the name)")
        a = p.parse_args(argv[1:])
        methods = dict(m.split("=", 1) for m in a.method)
        return summarize_dir(Path(a.run_dir), Path(a.server_reports) if a.server_reports else None,
                             dirs=a.models_dir, methods=methods)
    if argv and argv[0] == "run":
        argv = argv[1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help="folders under <root>/models (default: all)")
    p.add_argument("--images", type=int, default=0, help="first N images of each export (0: all)")
    p.add_argument("--batch-cts", type=int, default=128, help="as run_benchmark (0: whole layers)")
    p.add_argument("--threads", type=int, default=0, help="OMP_NUM_THREADS for the client (0: default)")
    p.add_argument("--host", help="default: MRC_SERVER_HOST from board.env")
    p.add_argument("--port", type=int, default=0, help="default: MRC_SERVER_PORT from board.env")
    p.add_argument("--out", help="default: <root>/results/bench-<timestamp>")
    p.add_argument("--quiet", action="store_true", help="don't echo the client's output")
    p.epilog = "Options after -- go to deploy.client, e.g. -- --security none"
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    a = p.parse_args(argv)
    a.client_args = extra
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
