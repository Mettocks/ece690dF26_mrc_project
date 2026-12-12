"""Message framing, the computation plan and a full client/server session.

The packages here are synthetic (random residues, small N), so these tests
check transport and bookkeeping, not encryption. The server's compute step is
the Python reference_matmul, and the client checks the result it receives
against the same kernel run locally.
"""

import json
import threading

import numpy as np
import pytest

from src.HEMatMul.packing.packing import (HEPackage, PackageKind, package_buffers,
                                          package_from_bytes, package_nbytes, reference_matmul,
                                          save_package)
from src.network import NetworkConfig, Server, connect
from src.protocol import (ClientSession, ComputationPlan, Hello, LayerSpec, Message, MessageType,
                          ProtocolError, RemoteError, ServerSession, decode, encode, receive, send)

N, MODULI, T_MOD = 64, (97, 193), 65537
PARAMS = {"ring_dim": N, "plain_modulus": T_MOD, "multiplicative_depth": 1}
HELLO = Hello(PARAMS, MODULI, {"public_key.bin": b"\x01\x02\x03"})


def random_package(kind, rows, cols, objects, chunks=1, copies=1, seed=0):
    C = 1 if kind == PackageKind.WEIGHT_PLAINTEXTS else 2
    moduli = np.array(MODULI, dtype=np.uint64)
    rng = np.random.default_rng(seed)
    data = np.stack([rng.integers(0, q, size=(objects, C, N), dtype=np.uint64) for q in MODULI])
    return HEPackage(kind, N, len(MODULI), objects, C, 512, rows, cols, chunks, copies, T_MOD,
                     moduli, data)


def inputs_for(spec, seed=0):
    return random_package(PackageKind.INPUT_CIPHERTEXTS, spec.m, spec.n,
                          spec.input_ciphertexts(N), spec.chunks(N), spec.copies(N), seed)


def weights_for(spec):
    groups = -(-spec.k // spec.copies(N))
    return random_package(PackageKind.WEIGHT_PLAINTEXTS, spec.n, spec.k, groups * spec.n,
                          copies=spec.copies(N), seed=100 + spec.index)


PLAN = ComputationPlan((
    LayerSpec(0, "features.0", "conv", 150, 3, 4, (1, 3, 12, 12), (1, 4, 10, 10)),   # 3 chunks
    LayerSpec(1, "features.2", "conv", 16, 5, 9, (1, 4, 4, 4), (1, 9, 4, 4), copy_pack=True),
    LayerSpec(2, "classifier.0", "linear", 1, 6, 2, (1, 6), (1, 2)),
), model="toy")


def test_message_round_trip_and_alignment():
    payload = np.arange(10, dtype=np.uint64)
    msg = Message(MessageType.LAYER_INPUT, {"layer": 3, "note": "é"},
                  {"odd": b"abc", "payload": [b"", memoryview(payload)]})
    frame = b"".join(bytes(part) for part in encode(msg))
    back = decode(bytearray(frame))
    assert back.type == MessageType.LAYER_INPUT and back.meta == {"layer": 3, "note": "é"}
    assert bytes(back.blobs["odd"]) == b"abc"
    assert np.array_equal(np.frombuffer(back.blobs["payload"], dtype=np.uint64), payload)
    start = frame.index(payload.tobytes())
    assert start % 8 == 0   # blobs are 8-byte aligned in the frame


def test_bad_messages_are_rejected():
    good = b"".join(bytes(p) for p in encode(Message(MessageType.READY)))
    with pytest.raises(ProtocolError, match="magic"):
        decode(b"XXXX" + good[4:])
    with pytest.raises(ProtocolError, match="version"):
        decode(good[:4] + b"\x09\x00" + good[6:])
    with pytest.raises(ProtocolError, match="unknown message type"):
        decode(good[:6] + b"\x63\x00" + good[8:])
    with pytest.raises(ProtocolError, match="unexpected bytes"):
        decode(good + b"\0" * 8)
    with pytest.raises(ProtocolError, match="too short"):
        decode(good[:5])
    with pytest.raises(RemoteError, match="boom"):
        Message(MessageType.ERROR, {"message": "boom"}).expect(MessageType.READY)
    with pytest.raises(ProtocolError, match="expected PLAN"):
        Message(MessageType.READY).expect(MessageType.PLAN)


def test_package_bytes_match_file(tmp_path):
    pkg = inputs_for(PLAN.layers[0])
    msg = decode(bytearray(b"".join(bytes(p) for p in encode(
        Message(MessageType.LAYER_INPUT, {"layer": 0}, {"package": package_buffers(pkg)})))))
    blob = msg.blobs["package"]
    save_package(pkg, tmp_path / "x.pkg")
    assert bytes(blob) == (tmp_path / "x.pkg").read_bytes()   # same bytes as the file format
    assert len(blob) == package_nbytes(pkg)
    back = package_from_bytes(blob)
    assert np.array_equal(back.data, pkg.data) and back.matrix_rows == 150
    with pytest.raises(ValueError, match="size"):
        package_from_bytes(bytes(blob)[:-8])


def test_plan_counts_and_json():
    a, b, c = PLAN.layers
    assert PLAN.num_matmuls == 3
    # m = 150 > N/2: three chunks per column, no copies.
    assert (a.chunks(N), a.copies(N), a.input_ciphertexts(N), a.result_ciphertexts(N)) == (3, 1, 9, 12)
    # m = 16 copy packed: floor(64/16) = 4 copies, so k = 9 needs 3 result ciphertexts.
    assert (b.copies(N), b.input_ciphertexts(N), b.result_ciphertexts(N)) == (4, 5, 3)
    assert PLAN.total_input_ciphertexts(N) == 9 + 5 + 6
    assert ComputationPlan.from_dict(json.loads(json.dumps(PLAN.to_dict()))) == PLAN
    bad = PLAN.to_dict() | {"num_matmuls": 2}
    with pytest.raises(ValueError):
        ComputationPlan.from_dict(bad)


def serve_in_thread(compute, plan_seen):
    server = Server(NetworkConfig(port=0))
    outcome = {}

    def body():
        try:
            with server.accept(timeout=10) as conn:
                session = ServerSession(conn)
                hello, plan = session.handshake()
                plan_seen.append((hello, plan))
                outcome["served"] = session.serve(compute)
        except Exception as error:
            outcome["error"] = error
        finally:
            server.close()

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return server.address, thread, outcome


def matmul(spec, package, session):
    return reference_matmul(package, weights_for(spec))   # raw payload; wrapped by the session


def test_full_session_over_tcp():
    seen = []
    address, thread, outcome = serve_in_thread(matmul, seen)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        session = ClientSession(conn)
        session.start(HELLO, PLAN)
        for spec in PLAN.layers:
            x = inputs_for(spec, seed=spec.index)
            y = session.run_layer(x)
            assert y.kind == PackageKind.RESULT_CIPHERTEXTS
            assert (y.matrix_rows, y.matrix_cols, y.copies) == (spec.m, spec.k, spec.copies(N))
            assert np.array_equal(y.data, reference_matmul(x, weights_for(spec)))
        session.finish()
    thread.join(10)
    assert "error" not in outcome and outcome["served"] == 3
    hello, plan = seen[0]
    assert plan == PLAN and hello.keys == HELLO.keys and hello.moduli == MODULI


def test_server_rejects_package_that_does_not_fit_plan():
    """A wrong-shaped package is reported to the client instead of computed on."""
    seen = []
    address, thread, outcome = serve_in_thread(matmul, seen)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        session = ClientSession(conn)
        session.start(HELLO, PLAN)
        wrong = inputs_for(PLAN.layers[1])              # layer 1's package sent as layer 0
        send(conn, Message(MessageType.LAYER_INPUT, {"layer": 0},
                           {"package": package_buffers(wrong)}))
        with pytest.raises(RemoteError, match="rows, plan says m = 150"):
            receive(conn).expect(MessageType.LAYER_RESULT)
    thread.join(10)
    assert isinstance(outcome["error"], ProtocolError)


def test_client_checks_before_sending_and_compute_errors_propagate():
    def broken(spec, package, session):
        raise RuntimeError("kernel failed")

    seen = []
    address, thread, outcome = serve_in_thread(broken, seen)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        session = ClientSession(conn)
        session.start(HELLO, PLAN)
        other_moduli = inputs_for(PLAN.layers[0])
        other_moduli.moduli = np.array([101, 193], dtype=np.uint64)
        with pytest.raises(ProtocolError, match="moduli"):
            session.run_layer(other_moduli)
        with pytest.raises(RemoteError, match="kernel failed"):
            session.run_layer(inputs_for(PLAN.layers[0]))
    thread.join(10)
    assert isinstance(outcome["error"], RuntimeError)


def test_plan_from_model():
    torch = pytest.importorskip("torch")
    from torch import nn
    from src.protocol import plan_from_model

    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(8, 4, 3, padding=1), nn.Flatten(), nn.Linear(4 * 4 * 4, 10))
    plan = plan_from_model(model, (1, 3, 8, 8), ring_dim=64, include_linear=True, label="tiny")
    assert plan.model == "tiny" and plan.num_matmuls == 3
    assert [(l.name, l.kind, l.m, l.n, l.k) for l in plan.layers] == [
        ("0", "conv", 64, 27, 8), ("3", "conv", 16, 72, 4), ("5", "linear", 1, 64, 10)]
    assert [l.copy_pack for l in plan.layers] == [False, True, True]
    assert plan.layers[1].input_shape == (1, 8, 4, 4)


def column_block(package, start, stop):
    """Columns [start, stop) of an input package, as their own package."""
    ch = package.chunks_per_column
    return HEPackage(package.kind, N, package.num_limbs, (stop - start) * ch, 2,
                     package.axis_width_bits, package.matrix_rows, stop - start, ch,
                     package.copies, package.plain_modulus, package.moduli,
                     np.ascontiguousarray(package.data[:, start * ch:stop * ch]))


@pytest.mark.parametrize("batch", [1, 2, 4, 100])
def test_streamed_layers_equal_whole_packages(batch):
    """Streaming X' in column blocks gives the server the same package as sending it whole."""
    seen, received = [], []

    def record(spec, package, session):
        received.append(package)
        return matmul(spec, package, session)

    address, thread, outcome = serve_in_thread(record, seen)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        session = ClientSession(conn)
        session.start(HELLO, PLAN)
        for spec in PLAN.layers:
            x = inputs_for(spec, seed=spec.index)
            calls = []

            def encrypt_columns(start, stop, x=x):
                calls.append((start, stop))
                return column_block(x, start, stop)

            y = session.run_layer_streamed(encrypt_columns, batch)
            assert calls == [(s, min(s + batch, spec.n)) for s in range(0, spec.n, batch)]
            assert np.array_equal(y.data, reference_matmul(x, weights_for(spec)))
            got = received[-1]
            assert (got.matrix_cols, got.num_objects, got.copies) == (spec.n, x.num_objects, x.copies)
            assert np.array_equal(got.data, x.data)
        session.finish()
    thread.join(10)
    assert "error" not in outcome and outcome["served"] == 3


def test_streamed_parts_out_of_order_are_rejected():
    seen = []
    address, thread, outcome = serve_in_thread(matmul, seen)
    spec = PLAN.layers[0]
    x = inputs_for(spec)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        session = ClientSession(conn)
        session.start(HELLO, PLAN)
        send(conn, Message(MessageType.LAYER_INPUT, {"layer": 0, "col_start": 0, "last": False},
                           {"package": package_buffers(column_block(x, 0, 1))}))
        send(conn, Message(MessageType.LAYER_INPUT, {"layer": 0, "col_start": 2, "last": True},
                           {"package": package_buffers(column_block(x, 2, 3))}))
        with pytest.raises(RemoteError, match="expected 1"):
            receive(conn).expect(MessageType.LAYER_RESULT)
    thread.join(10)
    assert isinstance(outcome["error"], ProtocolError)
