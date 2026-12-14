"""HE server for board benchmarks (run on zzgpu): every export on one port, until stopped.

    python misc/board_deploy/he_server.py --exports-root runs/deploy \
        --report-dir runs/board_server/$(date +%Y%m%d-%H%M%S)

Run it from the repo root on the GPU machine (torch + the x86 _hemm). It loads
the server.pt of every deploy.export_client folder it is given and answers each
client with the model its plan names (the export's --name), so the board can
run all models back to back without restarting the server. A failed or
dropped client is logged and the server keeps going.

With --report-dir it writes one JSON per inference,
<report-dir>/<model>/inference_<n>.json (model = the export's --name), with the time of every weight encoding
and OpenFHE product (as benchmark/bench_server.py records them) and the
server's peak RSS. board_bench.py summarize --server-reports joins them with the
board's client reports in order, so start the server with a fresh --report-dir
for each benchmark run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.bench_server import TimedBackend, _start_server_module, load_server_model  # noqa: E402
from benchmark.memory import peak_bytes  # noqa: E402
from src.network import NetworkConfig, Server  # noqa: E402
from src.protocol import ServerSession  # noqa: E402

log = logging.getLogger("board-he-server")


class ModelSlot:
    """One export: its InferenceServer, with every backend call timed into ``events``."""

    def __init__(self, start_server, model, export: Path, preencode: bool, max_weight_bytes):
        self.export, self.events, self.state, self.count = export, [], {"inference": 0}, 0

        def factory(hello):
            t0 = time.perf_counter()
            backend = TimedBackend(start_server.hemm_from_hello(hello), self.events, self.state)
            self.events.append({"inference": self.state["inference"], "op": "load_keys",
                                "layer": None, "seconds": time.perf_counter() - t0})
            return backend

        self.server = start_server.InferenceServer(model, preencode=preencode, backend_factory=factory,
                                                   max_weight_bytes=max_weight_bytes)


class MultiModelServer:
    def __init__(self, slots: dict, report_dir: Path | None):
        self.slots, self.report_dir, self.current = slots, report_dir, None

    def accept(self, hello, plan):
        slot = self.slots.get(plan.model)
        if slot is None and len(self.slots) == 1:
            slot = next(iter(self.slots.values()))       # its own check() explains a mismatch
        if slot is None:
            raise ValueError(f"model {plan.model!r} is not served here; serving {sorted(self.slots)}")
        self.current = slot
        slot.state["inference"] = slot.count
        slot.server.accept(hello, plan)

    def compute(self, spec, package, session):
        return self.current.server.compute(spec, package, session)

    def serve_connection(self, conn) -> None:
        self.current = None
        t0, wall0 = time.perf_counter(), time.time()
        session = ServerSession(conn)
        first = {name: len(slot.events) for name, slot in self.slots.items()}
        session.handshake(self.accept)
        slot = self.current
        layers = session.serve(self.compute)
        seconds = time.perf_counter() - t0
        name = next(n for n, s in self.slots.items() if s is slot)
        report = {"model": name, "inference": slot.count, "layers": layers, "seconds": seconds,
                  "started_unix": wall0, "bytes_received": conn.bytes_received,
                  "bytes_sent": conn.bytes_sent, "peak_rss_bytes": peak_bytes(),
                  "events": slot.events[first[name]:]}
        if self.report_dir is not None:
            path = self.report_dir / name / f"inference_{slot.count:03d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1))
        log.info("%s inference %d: %d layers in %.1fs, %.0f MiB in, %.1f MiB out", name, slot.count,
                 layers, seconds, conn.bytes_received / 2**20, conn.bytes_sent / 2**20)
        slot.count += 1


def find_exports(root: Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).rglob("server.pt")
                  if (p.parent / "client" / "manifest.json").exists())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", nargs="*", default=[], help="export folders (each with server.pt)")
    p.add_argument("--exports-root", help="serve every export found under this folder")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 behind an SSH tunnel (default); 0.0.0.0 to listen on every interface")
    p.add_argument("--port", type=int, default=50690)
    p.add_argument("--report-dir", help="write one timing JSON per inference here")
    p.add_argument("--max-weight-gib", type=float, default=2.0,
                   help="weight plaintexts encoded at a time per layer, as run_benchmark (0 = whole layer)")
    p.add_argument("--preencode", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    exports = [Path(e) for e in args.export]
    if args.exports_root:
        exports += find_exports(Path(args.exports_root))
    if not exports:
        p.error("give --export folders or --exports-root")

    start_server = _start_server_module()
    slots = {}
    for export in exports:
        model = load_server_model(export / "server.pt")
        label = model.label or export.name
        if label in slots:
            p.error(f"two exports are named {label!r}: {slots[label].export} and {export}")
        slots[label] = ModelSlot(start_server, model, export, args.preencode,
                                 int(args.max_weight_gib * 2**30) or None)
        log.info("serving %-28s %2d conv layers, t = %d  (%s)", label, len(model.layers),
                 model.plain_modulus, export)
    report_dir = Path(args.report_dir) if args.report_dir else None
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        log.info("timing reports -> %s", report_dir)
    try:
        with Server(NetworkConfig(args.host, args.port)) as server:
            return start_server.run(server, MultiModelServer(slots, report_dir))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
