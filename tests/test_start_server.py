"""scripts/start_server.py: handshake checks, per-layer weights, --once, and a real HE run."""

import importlib.util
import sys
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from src.HEMatMul import he_common  # noqa: E402
from src.HEMatMul.he_common import CONTEXT_FILE, PUBLIC_KEY_FILE  # noqa: E402
from src.HEMatMul.packing.packing import HEPackage, PackageKind  # noqa: E402
from src.model.quantize import (QuantConfig, bfv_plain_modulus, calibrate, conv_accumulate,  # noqa: E402
                                export_encoded, quantize_input, quantize_model, requantize)
from src.network import NetworkConfig, Server, connect  # noqa: E402
from src.protocol import ClientSession, Hello, RemoteError, plan_from_model  # noqa: E402
from src.protocol.plan import ComputationPlan  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "start_server", Path(__file__).resolve().parent.parent / "scripts" / "start_server.py")
start_server = importlib.util.module_from_spec(spec)
sys.modules["start_server"] = start_server
spec.loader.exec_module(start_server)

RING = 1024
T = bfv_plain_modulus(30, RING)
INPUT = (1, 3, 8, 8)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(4, 6, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return self.features(x)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    model = Tiny().eval()
    x = torch.randn(*INPUT)
    encoded = quantize_model(model, calibrate(model, [x], percentile=100),
                             QuantConfig(plain_modulus=T))
    path = export_encoded(encoded, tmp_path_factory.mktemp("enc") / "encoded.pt")
    return model, x, encoded, path


def hello_for(t=T, keys=True):
    params = {"ring_dim": RING, "plain_modulus": t, "multiplicative_depth": 1,
              "scaling_mod_size": 60, "security": "none", "axis_width_bits": 512}
    blobs = {CONTEXT_FILE: b"ctx", PUBLIC_KEY_FILE: b"pk"} if keys else {}
    return Hello(params, (101, 193), blobs)


class FakeBackend:
    """Stands in for HEMMServer: records weights, returns an all-zero result package."""

    def __init__(self):
        self.stored, self.log = {}, []

    def store_weights(self, name, W, copy_rows=0):
        self.stored[name] = (W, copy_rows)
        self.log.append(("store", name, copy_rows))
        return type("Info", (), {"plaintexts": W.size, "bytes": W.size})()

    def remove_weights(self, name):
        del self.stored[name]
        self.log.append(("remove", name))

    def plaintext_bytes(self, n, k, copy_rows=0):
        return n * k

    def multiply(self, name, package):
        assert name in self.stored
        groups = -(-self.stored[name][0].shape[1] // package.copies)
        data = np.zeros((package.num_limbs, groups * package.chunks_per_column, 2,
                         package.ring_dim), dtype=np.uint64)
        return HEPackage(PackageKind.RESULT_CIPHERTEXTS, package.ring_dim, package.num_limbs,
                         data.shape[1], 2, package.axis_width_bits, package.matrix_rows,
                         self.stored[name][0].shape[1], package.chunks_per_column,
                         package.copies, package.plain_modulus, package.moduli, data)


def fake_inputs(spec, hello):
    N, L = hello.ring_dim, len(hello.moduli)
    objects = spec.input_ciphertexts(N)
    return HEPackage(PackageKind.INPUT_CIPHERTEXTS, N, L, objects, 2, 512, spec.m, spec.n,
                     spec.chunks(N), spec.copies(N), hello.plain_modulus,
                     np.array(hello.moduli, dtype=np.uint64),
                     np.zeros((L, objects, 2, N), dtype=np.uint64))


def serve_once(inference_server):
    server = Server(NetworkConfig(port=0))
    outcome = {}

    def body():
        try:
            outcome["code"] = start_server.run(server, inference_server, once=True)
        finally:
            server.close()

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return server.address, thread, outcome


def test_model_loads_weights_in_server_form(tiny):
    _, _, encoded, path = tiny
    model = start_server.ServerModel.load(path)
    assert model.plain_modulus == T and list(model.layers) == ["features.0", "features.3"]
    W = model.layers["features.3"].W
    assert W.dtype == np.int64 and W.shape == (36, 6)
    assert np.array_equal(W, encoded["layers"][1]["weight_q"].numpy())


@pytest.mark.parametrize("hello,plan_edit,match", [
    (hello_for(t=65537), None, "encoded for t"),
    (hello_for(keys=False), None, "missing"),
    (hello_for(), "rename", "not in the model"),
    (hello_for(), "reshape", "pruned differently"),
])
def test_handshake_rejects_what_does_not_fit(tiny, hello, plan_edit, match):
    torch_model, _, _, path = tiny
    plan = plan_from_model(torch_model, INPUT, ring_dim=RING)
    d = plan.to_dict()
    if plan_edit == "rename":
        d["layers"][0]["name"] = "features.99"
    if plan_edit == "reshape":
        d["layers"][1]["k"] = 5
    plan = ComputationPlan.from_dict(d)
    inference = start_server.InferenceServer(start_server.ServerModel.load(path),
                                             backend_factory=lambda h: FakeBackend())
    address, thread, outcome = serve_once(inference)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        with pytest.raises(RemoteError, match=match):
            ClientSession(conn).start(hello, plan)
    thread.join(10)
    assert outcome["code"] == 1


@pytest.mark.parametrize("preencode", [False, True])
def test_once_serves_every_layer_then_exits(tiny, preencode):
    torch_model, _, _, path = tiny
    backend = FakeBackend()
    inference = start_server.InferenceServer(start_server.ServerModel.load(path),
                                             preencode=preencode,
                                             backend_factory=lambda h: backend)
    hello = hello_for()
    plan = plan_from_model(torch_model, INPUT, ring_dim=RING)
    address, thread, outcome = serve_once(inference)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        session = ClientSession(conn)
        session.start(hello, plan)
        for layer in plan.layers:
            result = session.run_layer(fake_inputs(layer, hello))
            assert (result.matrix_rows, result.matrix_cols) == (layer.m, layer.k)
        session.finish()
    thread.join(10)
    assert outcome["code"] == 0 and inference.inferences == 1
    expected_rows = [start_server.copy_rows(s) for s in plan.layers]
    assert [e[2] for e in backend.log if e[0] == "store"] == expected_rows
    # Lazy mode frees each layer after use; preencode keeps them all.
    assert set(backend.stored) == (set() if not preencode else {s.name for s in plan.layers})


@pytest.mark.skipif(he_common._hemm is None, reason="_hemm not built")
def test_real_inference_matches_integer_path(tiny, tmp_path):
    from src.HEMatMul.client.hemm_client import HEMMClient, HEParams
    from src.model.im2col import im2col, matrix_to_feature_map

    torch_model, x, encoded, path = tiny
    client = HEMMClient(HEParams(ring_dim=RING, plain_modulus=T, security="none"))
    hello = Hello.from_client(client, tmp_path / "keys")
    plan = plan_from_model(torch_model, INPUT, ring_dim=RING)
    inference = start_server.InferenceServer(start_server.ServerModel.load(path))
    address, thread, outcome = serve_once(inference)

    x_q = quantize_input(encoded, x)
    with connect(NetworkConfig(*address, timeout=60)) as conn:
        session = ClientSession(conn)
        session.start(hello, plan)
        for spec, layer in zip(plan.layers, encoded["layers"]):
            X = im2col(x_q, layer["kernel_size"], layer["stride"], layer["padding"],
                       layer["dilation"])[0]
            Y = client.decrypt(session.run_layer(client.encrypt(X.numpy(), copy_pack=spec.copy_pack)))
            expected, out_hw = conv_accumulate(layer, x_q)
            assert np.array_equal(Y + layer["bias_q"].numpy(), expected[0].numpy())
            # client side: bias, ReLU, pool, requantize
            v = matrix_to_feature_map(torch.from_numpy(Y)[None] + layer["bias_q"], out_hw).clamp(min=0)
            if layer["pool"] is not None:
                v = nn.functional.max_pool2d(v.double(), 2).long()
            if layer["requant_multiplier"] is not None:
                x_q = requantize(layer, v)
        session.finish()
    thread.join(60)
    assert outcome["code"] == 0
