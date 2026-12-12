"""Listening HE inference server: answers every encrypted conv layer a client sends.

    python scripts/start_server.py --model misc/runs/vgg16-he-int/encoded.pt
    python scripts/start_server.py --model encoded.pt --host 0.0.0.0 --once

The model is the integer-encoded file written by misc/he_encode_model.ipynb
(src.model.quantize.export_encoded). For each client the server:

1. HELLO: takes the client's BFV parameters (ring dimension, t, depth, ...),
   its RNS moduli, and its serialized context and public key. It refuses a
   plaintext modulus other than the one the model was encoded for, since the
   accumulator bounds were checked against that t.
2. PLAN: matches every layer of the client's ComputationPlan to an encoded
   conv layer by name and checks the matmul shape (n = K, k = C). Linear
   layers are refused (FC stays out of HE for now). Only then does it answer
   READY, so a mismatch is reported before any ciphertext is sent.
3. LAYER_INPUT i: encodes that layer's integer W' (K x C) as BFV plaintexts,
   with copy packing when the plan says the input is copy packed, computes
   Y = X' W' with OpenFHE (HEMMServer.multiply) and sends LAYER_RESULT i.
4. DONE: the inference is over. With --once the server exits; otherwise it
   waits for the next client.

Bias, ReLU, pooling and requantization stay on the client, as in
src/protocol/README.md; the server only ever sees ciphertexts.

Weight plaintexts are large: each weight is broadcast over a whole plaintext
(N * L * 8 bytes, 256 KiB at N = 16384, L = 2), so one VGG16 layer can need
several GiB. By default each layer is encoded just before its input arrives
and freed after its result is sent. --preencode encodes every layer during
the handshake and keeps them for later clients that send the same keys,
which trades memory for latency.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.HEMatMul.he_common import CONTEXT_FILE, PARAMS_FILE, PUBLIC_KEY_FILE, HEParams  # noqa: E402
from src.network import Server  # noqa: E402
from src.network.config import add_network_args, config_from_args  # noqa: E402
from src.protocol import ComputationPlan, Hello, LayerSpec, ServerSession  # noqa: E402

log = logging.getLogger("he-server")


# --------------------------------------------------------------------------
# The model, in the form the server needs
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class LayerWeights:
    name: str
    W: np.ndarray            # int64 [K, C], the im2col weight matrix W'
    acc_bound: int           # guaranteed max |X'W'| for inputs in the encoded range


@dataclass
class ServerModel:
    plain_modulus: int
    layers: dict             # name -> LayerWeights
    label: str = ""
    config: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "ServerModel":
        """Read an encoded model (src.model.quantize.export_encoded)."""
        from src.model.quantize import load_encoded   # needs torch only here
        encoded = load_encoded(path)
        layers = {}
        for layer in encoded["layers"]:
            W = layer["weight_q"].numpy().astype(np.int64)
            layers[layer["name"]] = LayerWeights(layer["name"], np.ascontiguousarray(W),
                                                 int(layer["acc_bound_max"]))
        return cls(int(encoded["plain_modulus"]), layers, Path(path).name, encoded.get("config", {}))

    def check(self, hello: Hello, plan: ComputationPlan) -> None:
        """Raise ValueError unless this client's settings and plan fit the model."""
        if hello.plain_modulus != self.plain_modulus:
            raise ValueError(f"the model was encoded for t = {self.plain_modulus}, the client "
                             f"uses t = {hello.plain_modulus}; set HEParams(plain_modulus="
                             f"{self.plain_modulus}) or re-encode the model")
        missing = [name for name in (CONTEXT_FILE, PUBLIC_KEY_FILE) if name not in hello.keys]
        if missing:
            raise ValueError(f"HELLO is missing {missing}; send Hello.from_client(client, key_dir)")
        for spec in plan.layers:
            if spec.kind != "conv":
                raise ValueError(f"layer {spec.name}: only conv layers are served (got {spec.kind})")
            if spec.name not in self.layers:
                raise ValueError(f"layer {spec.name}: not in the model; it has {list(self.layers)}")
            K, C = self.layers[spec.name].W.shape
            if (spec.n, spec.k) != (K, C):
                raise ValueError(f"layer {spec.name}: plan says n x k = {spec.n} x {spec.k}, "
                                 f"the model's W' is {K} x {C} (pruned differently?)")


# --------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------

def copy_rows(spec: LayerSpec) -> int:
    return spec.m if spec.copy_pack else 0


def keys_digest(hello: Hello) -> str:
    h = hashlib.sha256(json.dumps(hello.params, sort_keys=True).encode())
    for name in (CONTEXT_FILE, PUBLIC_KEY_FILE):
        h.update(hello.keys[name])
    return h.hexdigest()


def hemm_from_hello(hello: Hello):
    """An HEMMServer for the client's context and public key (no secret key)."""
    from src.HEMatMul.server.hemm_server import HEMMServer
    with tempfile.TemporaryDirectory(prefix="he-keys-") as directory:
        directory = Path(directory)
        for name in (CONTEXT_FILE, PUBLIC_KEY_FILE):
            (directory / name).write_bytes(hello.keys[name])
        HEParams(**hello.params)   # fail early on unknown fields
        (directory / PARAMS_FILE).write_text(json.dumps(hello.params))
        return HEMMServer.from_public(directory)


class InferenceServer:
    """Serves ServerModel to one client at a time.

    ``backend_factory(hello)`` builds the object that holds weights and
    multiplies (an HEMMServer by default; tests can pass a stand-in with the
    same store_weights / remove_weights / multiply / plaintext_bytes methods).
    """

    def __init__(self, model: ServerModel, preencode: bool = False, backend_factory=hemm_from_hello,
                 max_weight_bytes: int | None = None):
        self.model = model
        self.preencode = preencode
        # Without preencode, a layer whose weight plaintexts would exceed this many
        # bytes is multiplied in blocks of W' rows (see _compute_blocked).
        self.max_weight_bytes = max_weight_bytes
        self.backend_factory = backend_factory
        self._backend = None
        self._backend_key = None
        self._stored = set()     # (layer name, copy_rows) currently encoded in the backend
        self.inferences = 0

    def _backend_for(self, hello: Hello):
        key = keys_digest(hello)
        if self._backend is None or key != self._backend_key:
            t0 = time.perf_counter()
            self._backend, self._backend_key = self.backend_factory(hello), key
            self._stored = set()
            log.info("loaded client context and public key (N = %d, t = %d, %d limbs) in %.2fs",
                     hello.ring_dim, hello.plain_modulus, len(hello.moduli), time.perf_counter() - t0)
        else:
            log.info("same keys as the previous client; reusing the loaded context")
        return self._backend

    def _store(self, backend, spec: LayerSpec) -> None:
        t0 = time.perf_counter()
        info = backend.store_weights(spec.name, self.model.layers[spec.name].W, copy_rows(spec))
        log.info("  %-12s encoded W' %d x %d -> %d plaintexts (%.1f MiB) in %.2fs", spec.name,
                 spec.n, spec.k, info.plaintexts, info.bytes / 2**20, time.perf_counter() - t0)

    def accept(self, hello: Hello, plan: ComputationPlan) -> None:
        """Handshake check: settings and plan fit the model; load keys (and weights)."""
        self.model.check(hello, plan)
        backend = self._backend_for(hello)
        N = hello.ring_dim
        total = sum(backend.plaintext_bytes(s.n, s.k, copy_rows(s)) for s in plan.layers)
        largest = max(backend.plaintext_bytes(s.n, s.k, copy_rows(s)) for s in plan.layers)
        log.info("plan %r: %d conv layers, %d input / %d result ciphertexts; weight plaintexts "
                 "%.1f GiB in total, %.1f GiB for the largest layer", plan.model, plan.num_matmuls,
                 plan.total_input_ciphertexts(N), plan.total_result_ciphertexts(N),
                 total / 2**30, largest / 2**30)
        if self.preencode:
            for spec in plan.layers:
                self._ensure_stored(spec)

    def _ensure_stored(self, spec: LayerSpec) -> None:
        key = (spec.name, copy_rows(spec))
        if key not in self._stored:
            # store_weights replaces an encoding of the same layer with other copy_rows.
            self._stored = {k for k in self._stored if k[0] != spec.name}
            self._store(self._backend, spec)
            self._stored.add(key)

    def rows_per_block(self, spec: LayerSpec) -> int:
        """W' rows encoded at a time for this layer (spec.n = all of them)."""
        if self.preencode or not self.max_weight_bytes:
            return spec.n
        per_row = self._backend.plaintext_bytes(1, spec.k, copy_rows(spec))
        return max(1, min(spec.n, self.max_weight_bytes // per_row))

    def _compute_blocked(self, spec: LayerSpec, package, rows: int):
        """Y = X'W' as a sum over blocks of W' rows, encoding one block at a time.

        Block b multiplies the input ciphertexts of X' columns [j0, j1) by the
        plaintexts of W' rows [j0, j1). The block results are added limbwise
        mod q, which is exactly OpenFHE's EvalAdd in evaluation form, so the
        result is word for word what one full multiply gives, with weight
        memory bounded by max_weight_bytes.
        """
        backend = self._backend
        W = self.model.layers[spec.name].W
        chunks = package.chunks_per_column
        q = np.asarray(package.moduli, dtype=np.uint64).reshape(-1, 1, 1, 1)
        total = None
        t0 = time.perf_counter()
        for j0 in range(0, spec.n, rows):
            j1 = min(j0 + rows, spec.n)
            name = f"{spec.name}#{j0}"
            backend.store_weights(name, W[j0:j1], copy_rows(spec))
            part = dataclasses.replace(
                package, num_objects=(j1 - j0) * chunks, matrix_cols=j1 - j0,
                data=np.ascontiguousarray(package.data[:, j0 * chunks:j1 * chunks]))
            result = backend.multiply(name, part)
            backend.remove_weights(name)
            del part
            if total is None:
                total = result
            else:
                acc = total.data + result.data                  # < 2 * q < 2**64
                acc -= np.where(acc >= q, q, np.uint64(0))
                total = dataclasses.replace(total, data=acc)
        log.info("  layer %2d %-12s m=%-6d n=%-5d k=%-4d %5d ct in -> %4d ct out  %.2fs "
                 "(%d blocks of %d W' rows)", spec.index, spec.name, spec.m, spec.n, spec.k,
                 package.num_objects, total.num_objects, time.perf_counter() - t0,
                 -(-spec.n // rows), rows)
        return total

    def compute(self, spec: LayerSpec, package, session: ServerSession):
        backend = self._backend
        rows = self.rows_per_block(spec)
        if rows < spec.n:
            return self._compute_blocked(spec, package, rows)
        self._ensure_stored(spec)
        t0 = time.perf_counter()
        result = backend.multiply(spec.name, package)
        log.info("  layer %2d %-12s m=%-6d n=%-5d k=%-4d %5d ct in -> %4d ct out  %.2fs",
                 spec.index, spec.name, spec.m, spec.n, spec.k, package.num_objects,
                 result.num_objects, time.perf_counter() - t0)
        if not self.preencode:
            backend.remove_weights(spec.name)
            self._stored.discard((spec.name, copy_rows(spec)))
        return result

    def serve_connection(self, conn) -> int:
        """Run one client's whole inference. Returns the number of layers served."""
        session = ServerSession(conn)
        t0 = time.perf_counter()
        hello, plan = session.handshake(self.accept)
        served = session.serve(self.compute)
        self.inferences += 1
        log.info("inference %d done: %d layers in %.1fs, %.1f MiB received, %.1f MiB sent",
                 self.inferences, served, time.perf_counter() - t0,
                 conn.bytes_received / 2**20, conn.bytes_sent / 2**20)
        return served


def run(server: Server, inference_server: InferenceServer, once: bool = False) -> int:
    """Accept clients until interrupted (or after one inference with ``once``).

    Returns a process exit code: with ``once``, 1 if that inference failed.
    """
    log.info("listening on %s:%d", *server.address)
    while True:
        conn = server.accept()
        try:
            with conn:
                log.info("client %s connected", conn.peer)
                inference_server.serve_connection(conn)
        except Exception as error:   # keep serving other clients
            log.error("client failed: %s: %s", type(error).__name__, error)
            if once:
                return 1
            continue
        if once:
            return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="encoded model from misc/he_encode_model.ipynb (encoded.pt)")
    parser.add_argument("--once", action="store_true",
                        help="exit after one inference (one client session)")
    parser.add_argument("--preencode", action="store_true",
                        help="encode all weight plaintexts at handshake and keep them "
                             "(needs memory for every layer at once)")
    parser.add_argument("--max-weight-gib", type=float, default=0,
                        help="encode at most this much of a layer's weight plaintexts at a time "
                             "(multiply in blocks of W' rows; 0 = whole layer)")
    parser.add_argument("-v", "--verbose", action="store_true")
    add_network_args(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    model = ServerModel.load(args.model)
    log.info("model %s: %d conv layers, t = %d", model.label, len(model.layers), model.plain_modulus)
    inference_server = InferenceServer(model, preencode=args.preencode,
                                       max_weight_bytes=int(args.max_weight_gib * 2**30) or None)
    try:
        with Server(config_from_args(args)) as server:
            return run(server, inference_server, once=args.once)
    except KeyboardInterrupt:
        log.info("stopped after %d inferences", inference_server.inferences)
        return 0


if __name__ == "__main__":
    sys.exit(main())
