"""HE server for the demo: serves one or more deploy exports on one port, until stopped.

    python demo/demo_server.py --exports-root runs/deploy --host 0.0.0.0 --port 50690
    python demo/demo_server.py --export runs/deploy/chan_sens_heavy runs/deploy/hepex_r0.5_rows0.25

Run it on the server machine (needs torch to read server.pt, and _hemm).

Each export folder is what deploy/export_client.py wrote; this loads its
server.pt (the format benchmark/bench_server.py reads; scripts/start_server.py
expects the older encoded.pt format and refuses it). Every client handshake
names its model in the plan (the export's --name), and the server answers with
that model's weights, so the notebook's model dropdown works against one
server without restarting it. The per-connection work is
scripts/start_server.py's InferenceServer, unchanged: weights are encoded when
a layer's input arrives and freed afterwards, in blocks of at most
--max-weight-gib.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.bench_server import _start_server_module, load_server_model  # noqa: E402
from src.network import NetworkConfig, Server  # noqa: E402
from src.protocol import ServerSession  # noqa: E402

log = logging.getLogger("he-server")


class MultiModelServer:
    """Duck-types InferenceServer.serve_connection, picking the model by the plan's label."""

    def __init__(self, servers: dict):
        self.servers = servers
        self.current = None
        self.inferences = 0

    def accept(self, hello, plan):
        server = self.servers.get(plan.model)
        if server is None:
            if len(self.servers) == 1:
                server = next(iter(self.servers.values()))   # its own check() explains a mismatch
            else:
                raise ValueError(f"model {plan.model!r} is not served here; this server has "
                                 f"{sorted(self.servers)}")
        self.current = server
        log.info("client asks for model %r", plan.model)
        server.accept(hello, plan)

    def compute(self, spec, package, session):
        return self.current.compute(spec, package, session)

    def serve_connection(self, conn) -> int:
        session = ServerSession(conn)
        session.handshake(self.accept)
        served = session.serve(self.compute)
        self.inferences += 1
        log.info("inference %d (%s) done: %d layers", self.inferences, self.current.model.label,
                 served)
        return served


def find_exports(root: Path):
    return sorted(p.parent for p in Path(root).rglob("server.pt")
                  if (p.parent / "client" / "manifest.json").exists())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", nargs="*", default=[], help="export folders (each with server.pt)")
    p.add_argument("--exports-root", help="serve every export found under this folder")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=50690)
    p.add_argument("--max-weight-gib", type=float, default=2.0,
                   help="weight plaintexts encoded at a time per layer (0 = whole layer)")
    p.add_argument("--preencode", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    exports = [Path(e) for e in args.export]
    if args.exports_root:
        exports += find_exports(args.exports_root)
    if not exports:
        p.error("give --export folders or --exports-root")

    start_server = _start_server_module()
    servers = {}
    for export in exports:
        model = load_server_model(export / "server.pt")
        label = model.label or export.name
        servers[label] = start_server.InferenceServer(
            model, preencode=args.preencode,
            max_weight_bytes=int(args.max_weight_gib * 2**30) or None)
        log.info("serving %-28s %d conv layers, t = %d  (%s)", label, len(model.layers),
                 model.plain_modulus, export)
    try:
        with Server(NetworkConfig(args.host, args.port)) as server:
            return start_server.run(server, MultiModelServer(servers))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
