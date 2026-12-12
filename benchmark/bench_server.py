"""Benchmark server process: scripts/start_server.py's InferenceServer, with timings.

    python -m benchmark.bench_server --bundle server.pt --inferences 1 \
        --port-file port.txt --report server.json

Serves ``--inferences`` client sessions on 127.0.0.1 (port 0 by default: the
real port is written to --port-file), then writes a JSON report with the time
of every weight encoding and every OpenFHE product, and the process's peak RSS.
Run by benchmark/run_benchmark.py; it is a separate process so the client's
memory figures do not include the server.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from benchmark.memory import peak_bytes
from src.network import NetworkConfig, Server

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
except (OSError, AttributeError):
    _malloc_trim = None


def _start_server_module():
    """Import scripts/start_server.py (scripts/ is not a package)."""
    if "start_server" in sys.modules:
        return sys.modules["start_server"]
    spec = importlib.util.spec_from_file_location("start_server",
                                                  REPO_ROOT / "scripts" / "start_server.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["start_server"] = module
    spec.loader.exec_module(module)
    return module


class TimedBackend:
    """Wraps an HEMMServer (or a stand-in) and records how long each call takes."""

    def __init__(self, inner, events: list, state: dict):
        self.inner, self.events, self.state = inner, events, state

    def _record(self, op, name, seconds, **extra):
        # Blocked layers store their row blocks as "<layer>#<first row>".
        self.events.append({"inference": self.state["inference"], "op": op,
                            "layer": name.split("#")[0],
                            "seconds": seconds, **extra})

    def store_weights(self, name, W, copy_rows=0):
        t0 = time.perf_counter()
        info = self.inner.store_weights(name, W, copy_rows)
        self._record("encode_weights", name, time.perf_counter() - t0,
                     plaintexts=int(info.plaintexts), bytes=int(info.bytes))
        return info

    def multiply(self, name, package):
        t0 = time.perf_counter()
        result = self.inner.multiply(name, package)
        self._record("multiply", name, time.perf_counter() - t0,
                     input_cts=int(package.num_objects), result_cts=int(result.num_objects))
        return result

    def remove_weights(self, name):
        self.inner.remove_weights(name)
        if _malloc_trim is not None:     # hand the freed plaintexts back before the next layer
            _malloc_trim(0)

    def plaintext_bytes(self, n, k, copy_rows=0):
        return self.inner.plaintext_bytes(n, k, copy_rows)


def load_server_model(path):
    """ServerModel from a bundle written by run_benchmark (compacted W' per layer)."""
    start_server = _start_server_module()
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    layers = {name: start_server.LayerWeights(name, np.ascontiguousarray(entry["W"].numpy(),
                                                                         dtype=np.int64),
                                              int(entry["acc_bound"]))
              for name, entry in bundle["layers"].items()}
    return start_server.ServerModel(int(bundle["plain_modulus"]), layers, bundle.get("label", ""))


def serve(model, server: Server, inferences: int, preencode: bool = False,
          backend_factory=None, max_weight_bytes: int | None = None) -> dict:
    """Serve ``inferences`` sessions; return the timing report."""
    start_server = _start_server_module()
    events, state = [], {"inference": 0}
    inner_factory = backend_factory or start_server.hemm_from_hello

    def factory(hello):
        t0 = time.perf_counter()
        backend = TimedBackend(inner_factory(hello), events, state)
        events.append({"inference": state["inference"], "op": "load_keys", "layer": None,
                       "seconds": time.perf_counter() - t0})
        return backend

    inference_server = start_server.InferenceServer(model, preencode=preencode,
                                                    backend_factory=factory,
                                                    max_weight_bytes=max_weight_bytes)
    sessions = []
    for i in range(inferences):
        state["inference"] = i
        conn = server.accept()
        with conn:
            t0 = time.perf_counter()
            inference_server.serve_connection(conn)
            sessions.append({"inference": i, "seconds": time.perf_counter() - t0,
                             "bytes_received": conn.bytes_received, "bytes_sent": conn.bytes_sent})
    return {"events": events, "sessions": sessions, "peak_rss_bytes": peak_bytes(),
            "preencode": preencode}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--inferences", type=int, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--preencode", action="store_true")
    parser.add_argument("--max-weight-gib", type=float, default=0,
                        help="weight plaintexts encoded at a time per layer (0 = whole layer)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s server %(levelname)s %(message)s", datefmt="%H:%M:%S")

    model = load_server_model(args.bundle)
    with Server(NetworkConfig(args.host, args.port)) as server:
        tmp = Path(args.port_file + ".tmp")
        tmp.write_text(str(server.address[1]))
        tmp.rename(args.port_file)                     # atomic: the driver never sees half a number
        report = serve(model, server, args.inferences, args.preencode,
                       max_weight_bytes=int(args.max_weight_gib * 2**30) or None)
    report["max_weight_gib"] = args.max_weight_gib
    Path(args.report).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
