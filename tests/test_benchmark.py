"""benchmark/: model registry, row compaction and plan, and one encrypted inference."""

import threading

import pytest

torch = pytest.importorskip("torch")

from benchmark import models as registry  # noqa: E402
from benchmark.prepare import build_plan, kept_rows, prepare  # noqa: E402
from src.HEMatMul import he_common  # noqa: E402
from src.model.quantize import run_features_int  # noqa: E402
from src.pruning.checkpoint import save_pruned  # noqa: E402

RING = 1024
SIZE = 32


def test_registry_and_missing_models(tmp_path):
    assert [m.name for m in registry.select()] == [m.name for m in registry.MODELS]
    assert [m.name for m in registry.select(["chan_sens_heavy"])] == ["chan_sens_heavy"]
    with pytest.raises(ValueError, match="unknown model"):
        registry.select(["nope"])
    with pytest.raises(registry.ModelsNotFound, match="does not exist"):
        registry.resolve(registry.select(), tmp_path / "absent")
    entry = registry.select(["chan_sens_light"])[0]
    with pytest.raises(registry.ModelsNotFound, match="chan_sens_light"):
        registry.resolve([entry], tmp_path)
    (tmp_path / entry.path).parent.mkdir(parents=True)
    (tmp_path / entry.path).write_bytes(b"")
    assert registry.resolve([entry], tmp_path) == {entry.name: tmp_path / entry.path}


def test_models_dir_is_git_ignored():
    ignore = (registry.REPO_ROOT / ".gitignore").read_text().splitlines()
    assert "/models/" in ignore


def test_kept_rows():
    W = torch.tensor([[0, 0], [1, 0], [0, 0], [0, -2]])
    assert kept_rows(W).tolist() == [1, 3]
    assert kept_rows(W, skip_zero_rows=False).tolist() == [0, 1, 2, 3]
    assert kept_rows(torch.zeros(3, 2, dtype=torch.long)).tolist() == [0]


def masked_vgg11(path):
    """VGG11 with some im2col rows of features.3 zeroed, like HE-PEx row removal."""
    from torchvision.models import vgg11
    torch.manual_seed(0)
    model = vgg11(weights=None, num_classes=10).eval()
    with torch.no_grad():
        w = model.features[3].weight                      # [128, 64, 3, 3]
        w.view(w.shape[0], -1)[:, ::3] = 0                # every third row of W' is zero
    save_pruned(path, model, arch="vgg11", image_size=SIZE)
    return model


def test_prepare_compacts_zero_rows(tmp_path):
    masked_vgg11(tmp_path / "m.pt")
    calib = torch.randn(4, 3, SIZE, SIZE)
    prep = prepare("m", tmp_path / "m.pt", calib, None, RING, 30)
    assert prep["image_size"] == SIZE
    spec = {s.name: s for s in prep["plan"].layers}
    assert spec["features.3"].n == 576 - 192
    assert spec["features.0"].n == 27
    assert prep["server_bundle"]["layers"]["features.3"]["W"].shape == (384, 128)
    client_layer = prep["client_bundle"]["layers"][1]
    assert "weight_q" not in client_layer and len(client_layer["kept_rows"]) == 384
    assert prep["counts"]["plan_input_cts"] == prep["counts"]["he_cost_input_cts"]
    dense = prepare("m", tmp_path / "m.pt", calib, None, RING, 30, skip_zero_rows=False)
    assert dense["plan"].layers[1].n == 576


def test_im2col_columns_matches_full_im2col():
    from benchmark.bench_client import im2col_columns
    from src.model.im2col import im2col
    x = torch.randint(0, 255, (1, 5, 7, 7))
    layer = {"kernel_size": (3, 3), "stride": (1, 1), "padding": (1, 1), "dilation": (1, 1)}
    full = im2col(x, **layer)[0]
    for cols in ([0, 1, 2], [4, 9, 10, 30, 44], [17], list(range(45))):
        cols = torch.tensor(cols)
        assert (im2col_columns(x, layer, cols) == full[:, cols].numpy()).all()


@pytest.mark.skipif(he_common._hemm is None, reason="_hemm not built")
@pytest.mark.parametrize("batch_cts,max_weight_bytes", [(0, None), (50, 2_000_000)])
def test_encrypted_inference_matches_plaintext(tmp_path, batch_cts, max_weight_bytes):
    """Whole packages, and streamed inputs with the server multiplying in W' row blocks."""
    from benchmark import bench_client, bench_server
    from benchmark.memory import PeakTracker
    from src.HEMatMul.client.hemm_client import HEMMClient
    from src.HEMatMul.he_common import HEParams
    from src.network import NetworkConfig, Server
    from src.protocol import ComputationPlan, Hello

    masked_vgg11(tmp_path / "m.pt")
    calib = torch.randn(4, 3, SIZE, SIZE)
    prep = prepare("m", tmp_path / "m.pt", calib, None, RING, 30)
    torch.save(prep["server_bundle"], tmp_path / "server.pt")
    torch.save(prep["client_bundle"], tmp_path / "client.pt")
    server_model = bench_server.load_server_model(tmp_path / "server.pt")
    bundle = torch.load(tmp_path / "client.pt", weights_only=True)

    client = HEMMClient(HEParams(ring_dim=RING, plain_modulus=prep["plain_modulus"], security="none"))
    hello = Hello.from_client(client, tmp_path / "keys")
    plan = ComputationPlan.from_dict(bundle["plan"])
    x = torch.randn(1, 3, SIZE, SIZE)

    with Server(NetworkConfig("127.0.0.1", 0)) as server:
        report = {}
        thread = threading.Thread(target=lambda: report.update(bench_server.serve(
            server_model, server, 1, max_weight_bytes=max_weight_bytes)))
        thread.start()
        features, rows, session = bench_client.run_image(
            client, hello, plan, bundle["layers"], x, NetworkConfig("127.0.0.1", server.address[1]),
            PeakTracker(), 0, batch_cts)
        thread.join(timeout=60)

    assert torch.equal(features, run_features_int(prep["encoded"], x, simulate_he=True))
    assert [r["n"] for r in rows] == [s.n for s in plan.layers]
    assert sum(r["input_cts"] for r in rows) == plan.total_input_ciphertexts(RING)
    assert all(r["encrypt_s"] > 0 and r["peak_rss_bytes"] > 0 for r in rows)
    if batch_cts:                                       # m <= N here, so one ciphertext per column
        assert all(r["input_parts"] == -(-r["n"] // batch_cts) for r in rows)
        assert max(r["largest_part_bytes"] for r in rows) < max(r["input_package_bytes"] for r in rows)
    ops = [e["op"] for e in report["events"]]
    assert ops.count("multiply") == ops.count("encode_weights")
    if max_weight_bytes:
        assert ops.count("multiply") > len(plan.layers)          # some layers were blocked
    else:
        assert ops.count("multiply") == len(plan.layers)
    assert report["peak_rss_bytes"] > 0 and session["bytes_sent"] > 0
