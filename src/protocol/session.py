"""The conversation between HE client and server, on top of a Connection.

    client                                  server
      HELLO  (params, moduli, [keys])  ->
                                       <-  READY
      PLAN   (ComputationPlan)         ->
                                       <-  READY
      LAYER_INPUT  0 (package)         ->
                                       <-  LAYER_RESULT 0 (package)
      ...   one round trip per layer in the plan, in order ...
      DONE                             ->

Either side may send ERROR instead of its next message and then close; the
other side raises RemoteError. The server checks every package against the
plan and the HELLO parameters before calling the compute function, so a
mismatch is reported to the client instead of producing garbage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

from src.HEMatMul.packing.packing import (HEPackage, PackageKind, package_buffers,
                                          package_from_bytes)
from src.protocol.messages import (Message, MessageType, ProtocolError, RemoteError, receive,
                                   send)
from src.protocol.plan import ComputationPlan, LayerSpec

PACKAGE = "package"


@dataclass(frozen=True)
class Hello:
    """Crypto setup the client announces.

    ``params`` is HEParams as a dict (ring_dim, plain_modulus, depth, ...);
    ``moduli`` are the RNS limb moduli OpenFHE chose, which every package must
    match. ``keys`` holds opaque blobs such as the serialized context and
    public key (the files HEMMClient.export_public writes); never the secret key.
    """
    params: dict
    moduli: tuple
    keys: dict = field(default_factory=dict)

    @property
    def ring_dim(self) -> int:
        return int(self.params["ring_dim"])

    @property
    def plain_modulus(self) -> int:
        return int(self.params["plain_modulus"])

    @classmethod
    def from_client(cls, client, key_dir=None) -> "Hello":
        """From an HEMMClient. With ``key_dir``, attach export_public's files."""
        keys = {}
        if key_dir is not None:
            from pathlib import Path
            from src.HEMatMul.client.hemm_client import CONTEXT_FILE, PUBLIC_KEY_FILE
            client.export_public(key_dir)
            keys = {name: Path(key_dir, name).read_bytes() for name in (CONTEXT_FILE, PUBLIC_KEY_FILE)}
        return cls(asdict(client.params), tuple(client.moduli), keys)


def package_message(kind: MessageType, layer: int, package: HEPackage) -> Message:
    return Message(kind, {"layer": layer}, {PACKAGE: package_buffers(package)})


def check_package(package: HEPackage, hello: Hello, spec: LayerSpec, kind: PackageKind) -> None:
    """Raise ProtocolError unless ``package`` is what ``spec`` says it should be."""
    def need(ok, what):
        if not ok:
            raise ProtocolError(f"layer {spec.index} ({spec.name}): {what}")
    N = package.ring_dim
    need(package.kind == kind, f"expected a {kind.name} package, got {package.kind.name}")
    need(N == hello.ring_dim, f"ring dimension {N}, expected {hello.ring_dim}")
    need(package.plain_modulus == hello.plain_modulus, "plaintext modulus differs from HELLO")
    need(tuple(int(q) for q in package.moduli) == tuple(hello.moduli), "RNS moduli differ from HELLO")
    need(package.matrix_rows == spec.m, f"matrix has {package.matrix_rows} rows, plan says m = {spec.m}")
    if kind == PackageKind.INPUT_CIPHERTEXTS:
        need(package.matrix_cols == spec.n, f"matrix has {package.matrix_cols} cols, plan says n = {spec.n}")
        need(package.copies == spec.copies(N), f"{package.copies} copies, plan says {spec.copies(N)}")
        need(package.num_objects == spec.input_ciphertexts(N),
             f"{package.num_objects} ciphertexts, plan says {spec.input_ciphertexts(N)}")
    else:
        need(package.matrix_cols == spec.k, f"matrix has {package.matrix_cols} cols, plan says k = {spec.k}")
        need(package.num_objects == spec.result_ciphertexts(N),
             f"{package.num_objects} ciphertexts, plan says {spec.result_ciphertexts(N)}")


def _package_of(message: Message, layer: int) -> HEPackage:
    if message.meta.get("layer") != layer:
        raise ProtocolError(f"expected layer {layer}, got {message.meta.get('layer')}")
    if PACKAGE not in message.blobs:
        raise ProtocolError("message has no package")
    return package_from_bytes(message.blobs[PACKAGE])


def _send_error(conn, error: Exception) -> None:
    try:
        send(conn, Message(MessageType.ERROR, {"message": f"{type(error).__name__}: {error}"}))
    except OSError:
        pass


class ClientSession:
    """Drives the protocol from the client (key-holder) side."""

    def __init__(self, conn):
        self.conn = conn
        self.hello: Hello | None = None
        self.plan: ComputationPlan | None = None
        self._next_layer = 0

    def start(self, hello: Hello, plan: ComputationPlan) -> None:
        """Send HELLO and PLAN; returns once the server accepted both."""
        send(self.conn, Message(MessageType.HELLO,
                                {"params": hello.params, "moduli": [int(q) for q in hello.moduli]},
                                dict(hello.keys)))
        receive(self.conn).expect(MessageType.READY)
        send(self.conn, Message(MessageType.PLAN, plan.to_dict()))
        receive(self.conn).expect(MessageType.READY)
        self.hello, self.plan = hello, plan

    def run_layer(self, package: HEPackage) -> HEPackage:
        """Send the next layer's input package; return its result package."""
        if self.plan is None:
            raise ProtocolError("call start() first")
        layer = self._next_layer
        if layer >= self.plan.num_matmuls:
            raise ProtocolError(f"the plan has only {self.plan.num_matmuls} layers")
        spec = self.plan.layers[layer]
        check_package(package, self.hello, spec, PackageKind.INPUT_CIPHERTEXTS)
        send(self.conn, package_message(MessageType.LAYER_INPUT, layer, package))
        result = _package_of(receive(self.conn).expect(MessageType.LAYER_RESULT), layer)
        check_package(result, self.hello, spec, PackageKind.RESULT_CIPHERTEXTS)
        self._next_layer += 1
        return result

    def finish(self) -> None:
        send(self.conn, Message(MessageType.DONE))

    def abort(self, error: Exception) -> None:
        _send_error(self.conn, error)


# compute(spec, input_package, session) -> result package (or a raw result
# payload array of shape (L, T, 2, N), wrapped into a package for you).
ComputeFn = Callable[[LayerSpec, HEPackage, "ServerSession"], object]


class ServerSession:
    """Answers one client. ``serve`` runs the whole conversation."""

    def __init__(self, conn):
        self.conn = conn
        self.hello: Hello | None = None
        self.plan: ComputationPlan | None = None

    def handshake(self, accept: Callable[[Hello, ComputationPlan], None] | None = None
                  ) -> tuple[Hello, ComputationPlan]:
        """Receive HELLO and PLAN, answering READY to each.

        ``accept(hello, plan)``, if given, runs before the final READY. Anything
        it raises (for example: no weights for a layer in the plan, or a
        plaintext modulus the model was not encoded for) is sent to the client
        as ERROR and re-raised here.
        """
        try:
            msg = receive(self.conn).expect(MessageType.HELLO)
            hello = Hello(msg.meta["params"], tuple(msg.meta["moduli"]),
                          {name: bytes(blob) for name, blob in msg.blobs.items()})
            send(self.conn, Message(MessageType.READY))
            msg = receive(self.conn).expect(MessageType.PLAN)
            plan = ComputationPlan.from_dict(msg.meta)
        except (ProtocolError, KeyError, TypeError, ValueError) as error:
            _send_error(self.conn, error)
            raise
        if accept is not None:
            try:
                accept(hello, plan)
            except RemoteError:
                raise
            except Exception as error:
                _send_error(self.conn, error)
                raise
        send(self.conn, Message(MessageType.READY))
        self.hello, self.plan = hello, plan
        return hello, plan

    def serve(self, compute: ComputeFn) -> int:
        """Handshake, then answer every layer with ``compute``. Returns layers served."""
        if self.plan is None:
            self.handshake()
        for spec in self.plan.layers:
            msg = receive(self.conn)
            if msg.type == MessageType.DONE:   # client stopped early
                return spec.index
            try:
                package = _package_of(msg.expect(MessageType.LAYER_INPUT), spec.index)
                check_package(package, self.hello, spec, PackageKind.INPUT_CIPHERTEXTS)
                result = compute(spec, package, self)
                if not isinstance(result, HEPackage):
                    result = result_package(package, spec, result)
                check_package(result, self.hello, spec, PackageKind.RESULT_CIPHERTEXTS)
            except RemoteError:
                raise
            except Exception as error:
                _send_error(self.conn, error)
                raise
            send(self.conn, package_message(MessageType.LAYER_RESULT, spec.index, result))
        receive(self.conn).expect(MessageType.DONE)
        return self.plan.num_matmuls


def result_package(inputs: HEPackage, spec: LayerSpec, data) -> HEPackage:
    """Wrap a raw result payload (L, groups * chunks, 2, N) as a result package."""
    import numpy as np
    return HEPackage(PackageKind.RESULT_CIPHERTEXTS, inputs.ring_dim, inputs.num_limbs,
                     data.shape[1], 2, inputs.axis_width_bits, spec.m, spec.k,
                     inputs.chunks_per_column, inputs.copies, inputs.plain_modulus,
                     np.asarray(inputs.moduli, dtype=np.uint64), np.asarray(data, dtype=np.uint64))
