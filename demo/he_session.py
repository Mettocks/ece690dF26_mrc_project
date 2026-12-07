"""Run the HE client and server as two processes and multiply a few layers.

Terminal 1 (server; listens on 127.0.0.1:50690 unless told otherwise):
    python demo/he_session.py server [--host 0.0.0.0] [--port 50690]

Terminal 2 (client; holds the secret key):
    python demo/he_session.py client [--host <server ip>] [--port 50690]

HE_HOST / HE_PORT work instead of --host / --port. The client sends HELLO
(crypto params and its public key), a toy 3-layer ComputationPlan, then one
encrypted X' per layer; the server encodes that layer's W' with the client's
public context and returns the encrypted product. The client decrypts each
result and checks it against X' W' in NumPy. Both sides derive W' from the
layer index, standing in for the real model weights.

Needs the compiled _hemm module (see src/HEMatMul/README.md). Uses N = 1024
without a security level for speed; pass --secure for N = 16384, 128-bit.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.HEMatMul.client.hemm_client import (CONTEXT_FILE, PUBLIC_KEY_FILE, HEMMClient, HEParams,  # noqa: E402
                                             package_from_native, require_native)
from src.network import Server, add_network_args, config_from_args, connect  # noqa: E402
from src.protocol import ClientSession, ComputationPlan, Hello, LayerSpec, ServerSession  # noqa: E402

TOY_PLAN = ComputationPlan((
    LayerSpec(0, "conv-a", "conv", 1500, 27, 8),                    # m > N: 2 chunks per column
    LayerSpec(1, "conv-b", "conv", 256, 72, 16, copy_pack=True),    # 4 copies per ciphertext
    LayerSpec(2, "fc", "linear", 1, 64, 10),
), model="toy")


def layer_weights(spec: LayerSpec) -> np.ndarray:
    return np.random.default_rng(1000 + spec.index).integers(-4, 5, (spec.n, spec.k))


def run_server(args) -> None:
    native = require_native()
    with Server(config_from_args(args)) as server:
        print(f"server listening on {server.address[0]}:{server.address[1]}")
        with server.accept() as conn:
            print(f"client connected from {conn.peer[0]}:{conn.peer[1]}")
            session = ServerSession(conn)
            hello, plan = session.handshake()
            with tempfile.TemporaryDirectory() as keys:
                for name in (CONTEXT_FILE, PUBLIC_KEY_FILE):
                    Path(keys, name).write_bytes(hello.keys[name])
                context = native.Context.load(str(Path(keys, CONTEXT_FILE)))
                public_key = native.PublicKey.load(str(Path(keys, PUBLIC_KEY_FILE)))
            packer = native.Packer(context, public_key, int(hello.params["axis_width_bits"]))
            print(f"N = {hello.ring_dim}, {len(hello.moduli)} limbs, "
                  f"{plan.num_matmuls} matmuls to compute for '{plan.model}'")

            def compute(spec, x_pkg, _session):
                start = time.perf_counter()
                w_pkg = package_from_native(packer.pack_weights(
                    layer_weights(spec), spec.m if spec.copy_pack else 0))
                y_pkg = package_from_native(native.reference_matmul(x_pkg, w_pkg))
                print(f"  layer {spec.index} {spec.name}: {x_pkg.num_objects} ciphertexts in, "
                      f"{y_pkg.num_objects} out, {time.perf_counter() - start:.2f} s")
                return y_pkg

            session.serve(compute)
        print(f"done; received {conn.bytes_received / 1e6:.1f} MB, sent {conn.bytes_sent / 1e6:.1f} MB")


def run_client(args) -> None:
    params = HEParams() if args.secure else HEParams(ring_dim=1024, security="none")
    client = HEMMClient(params)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as keys, \
            connect(config_from_args(args), retries=args.retries) as conn:
        print(f"connected to {conn.peer[0]}:{conn.peer[1]}")
        session = ClientSession(conn)
        session.start(Hello.from_client(client, keys), TOY_PLAN)
        for spec in TOY_PLAN.layers:
            X = rng.integers(-4, 5, (spec.m, spec.n))
            start = time.perf_counter()
            Y = client.decrypt(session.run_layer(client.encrypt(X, copy_pack=spec.copy_pack)))
            ok = np.array_equal(Y, X @ layer_weights(spec))
            print(f"  layer {spec.index} {spec.name} ({spec.m}x{spec.n} @ {spec.n}x{spec.k}): "
                  f"{'correct' if ok else 'WRONG'}, {time.perf_counter() - start:.2f} s")
            if not ok:
                raise SystemExit(1)
        session.finish()
        print(f"done; sent {conn.bytes_sent / 1e6:.1f} MB, received {conn.bytes_received / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=["server", "client"])
    add_network_args(parser)
    parser.add_argument("--secure", action="store_true", help="client: N = 16384, 128-bit security")
    parser.add_argument("--retries", type=int, default=20,
                        help="client: connection attempts while the server starts")
    args = parser.parse_args()
    (run_server if args.role == "server" else run_client)(args)


if __name__ == "__main__":
    main()
