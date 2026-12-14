"""deploy/: NumPy ops vs the torch path, the export format, and one encrypted inference."""

import subprocess
import sys
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deploy import numpy_ops as ops  # noqa: E402
from src.HEMatMul import he_common  # noqa: E402
from src.model import quantize as tq  # noqa: E402
from src.model.im2col import im2col, matrix_to_feature_map  # noqa: E402
from src.pruning.checkpoint import save_pruned  # noqa: E402

RING = 1024
SIZE = 32


def test_client_imports_without_torch():
    """deploy.client must not pull in torch (the board has none)."""
    code = ("import sys; sys.modules['torch'] = None; sys.modules['torchvision'] = None\n"
            "import deploy.client, deploy.numpy_ops, deploy.model_format\n"
            "assert sys.modules.get('torch') is None")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(__import__("pathlib").Path(
        __file__).resolve().parent.parent))


@pytest.mark.parametrize("conv", [dict(kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), dilation=(1, 1)),
                                  dict(kernel_size=(3, 2), stride=(2, 1), padding=(0, 1), dilation=(1, 2))])
def test_im2col_matches_torch(conv):
    x = torch.randint(-100, 255, (2, 5, 9, 8))
    assert np.array_equal(ops.im2col(x.numpy(), **conv), im2col(x, **conv).numpy())


def test_im2col_columns_matches_bench_client():
    from benchmark.bench_client import im2col_columns
    x = torch.randint(0, 255, (1, 5, 7, 7))
    layer = {"kernel_size": (3, 3), "stride": (1, 1), "padding": (1, 1), "dilation": (1, 1)}
    for cols in ([0, 1, 2], [4, 9, 10, 30, 44], [17], list(range(45))):
        expected = im2col_columns(x, layer, torch.tensor(cols))
        got = ops.im2col_columns(x.numpy(), layer, np.array(cols))
        assert got.dtype == np.int64 and got.flags.c_contiguous and np.array_equal(got, expected)


@pytest.mark.parametrize("pool", [dict(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
                                  dict(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=True),
                                  dict(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=True),
                                  dict(kernel_size=3, stride=1, padding=0, dilation=2, ceil_mode=False)])
def test_max_pool_matches_torch(pool):
    x = torch.randint(-1000, 1000, (2, 3, 9, 7))
    expected = torch.nn.functional.max_pool2d(x.double(), **pool).long()
    assert np.array_equal(ops.max_pool2d(x.numpy(), **pool), expected.numpy())


@pytest.mark.parametrize("out", [(7, 7), (1, 1), (2, 2), (3, 5)])
def test_adaptive_avg_pool_matches_torch(out):
    for hw in ((2, 2), (4, 4), (7, 7), (5, 3)):
        x = torch.randn(2, 4, *hw)
        expected = torch.nn.functional.adaptive_avg_pool2d(x, out).numpy()
        np.testing.assert_allclose(ops.adaptive_avg_pool2d(x.numpy(), out), expected, rtol=1e-6, atol=1e-6)


def masked_vgg11(path, num_classes=10):
    """VGG11 with every third im2col row of features.3 zeroed, like HE-PEx row removal."""
    from torchvision.models import vgg11
    torch.manual_seed(0)
    model = vgg11(weights=None, num_classes=num_classes).eval()
    with torch.no_grad():
        w = model.features[3].weight
        w.view(w.shape[0], -1)[:, ::3] = 0
    save_pruned(path, model, arch="vgg11", image_size=SIZE)
    return model


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from deploy.export_client import export
    tmp = tmp_path_factory.mktemp("deploy")
    masked_vgg11(tmp / "m.pt")
    result = export(tmp / "m.pt", tmp / "out", data="fake", images=2, calib_samples=4,
                    ring_dim=RING, t_bits=30)
    return result


def plaintext_features(layers, server_layers, t, x):
    """The NumPy client's per-layer steps with X' @ W' done in the clear instead of HE (one image)."""
    x_q = ops.quantize_input(layers[0], x)
    for i, layer in enumerate(layers):
        out_hw = ops.output_size(x_q.shape[-2], x_q.shape[-1], layer["kernel_size"],
                                 layer["stride"], layer["padding"], layer["dilation"])
        X = ops.im2col_columns(x_q, layer, layer["kept_rows"])
        Y = X @ server_layers[layer["name"]]["W"].numpy()
        acc = ops.centered_mod(Y[None] + layer["bias_q"], t)
        x_q = ops.finish_layer(layer, ops.matrix_to_feature_map(acc, out_hw), i + 1 == len(layers))
    return x_q


def test_export_and_plaintext_parity(exported):
    from deploy.model_format import load_client_model
    out, prep = exported["out"], exported["prep"]
    model = load_client_model(out / "client")
    assert "weight_q" not in model["layers"][0]
    assert len(model["layers"][1]["kept_rows"]) == 384                   # zero rows dropped
    assert model["plan"] == prep["plan"].to_dict()
    x = np.load(out / "images.npy")
    ref = np.load(out / "reference.npz")
    feats = np.concatenate([plaintext_features(model["layers"], prep["server_bundle"]["layers"],
                                               model["plain_modulus"], x[i:i + 1])
                            for i in range(len(x))])
    assert np.array_equal(feats, ref["features"])                       # integer path is exact
    assert np.array_equal(feats, tq.run_features_int(prep["encoded"], torch.from_numpy(x)).numpy())
    logits = ops.run_head(model["head"], feats)
    np.testing.assert_allclose(logits, ref["logits"], rtol=1e-4, atol=1e-4)
    assert (logits.argmax(1) == ref["logits"].argmax(1)).all()


@pytest.mark.parametrize("dtype,tol", [("float16", 5e-2), ("int8", 2e-1)])
def test_smaller_classifier(tmp_path, exported, dtype, tol):
    from deploy.export_client import export_head
    head = export_head(exported["prep"]["model"], dtype)
    feats = np.load(exported["out"] / "reference.npz")["features"]
    logits = ops.run_head(head, feats)
    ref = np.load(exported["out"] / "reference.npz")["logits"]
    assert np.abs(logits - ref).max() < tol * max(1.0, np.abs(ref).max())


def test_finish_layer_matches_torch():
    layer = {"relu": True, "pool": {"kernel_size": 2, "stride": 2, "padding": 0, "dilation": 1,
                                    "ceil_mode": False},
             "requant_multiplier": torch.randint(2 ** 23, 2 ** 24, (4,)),
             "requant_shift": torch.randint(20, 40, (4,)), "output_qmax": 255}
    acc = torch.randint(-2 ** 29, 2 ** 29, (1, 4, 6, 6))
    expected = tq.finish_layer(layer, acc, last=False)
    np_layer = {**layer, "requant_multiplier": layer["requant_multiplier"].numpy(),
                "requant_shift": layer["requant_shift"].numpy()}
    assert np.array_equal(ops.finish_layer(np_layer, acc.numpy(), last=False), expected.numpy())
    t = 2 ** 30 + 1
    assert np.array_equal(ops.centered_mod(acc.numpy() * 3, t), tq.centered_mod(acc * 3, t).numpy())


@pytest.mark.skipif(he_common._hemm is None, reason="_hemm not built")
@pytest.mark.parametrize("batch_cts", [0, 50])
def test_encrypted_inference_matches_torch(exported, batch_cts):
    from benchmark import bench_server
    from deploy.client import encrypted_features
    from deploy.model_format import load_client_model
    from src.HEMatMul.client.hemm_client import HEMMClient
    from src.HEMatMul.he_common import HEParams
    from src.network import NetworkConfig, Server
    from src.protocol import ComputationPlan, Hello

    out = exported["out"]
    model = load_client_model(out / "client")
    server_model = bench_server.load_server_model(out / "server.pt")
    client = HEMMClient(HEParams(ring_dim=RING, plain_modulus=model["plain_modulus"], security="none"))
    hello = Hello.from_client(client, out / f"keys{batch_cts}")
    plan = ComputationPlan.from_dict(model["plan"])
    x = np.load(out / "images.npy")[:1]
    with Server(NetworkConfig("127.0.0.1", 0)) as server:
        thread = threading.Thread(target=lambda: bench_server.serve(server_model, server, 1))
        thread.start()
        feats, rows = encrypted_features(client, hello, plan, model["layers"], x,
                                         NetworkConfig("127.0.0.1", server.address[1]),
                                         batch_cts=batch_cts)
        thread.join(timeout=60)
    ref = np.load(out / "reference.npz")
    assert np.array_equal(feats, ref["features"][:1])
    assert sum(r["input_cts"] for r in rows) == plan.total_input_ciphertexts(RING)
    logits = ops.run_head(model["head"], feats)
    assert logits.argmax() == ref["logits"][0].argmax()
