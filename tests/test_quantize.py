"""Integer encoding of the conv layers (src/model/quantize.py)."""

import itertools

import pytest
import torch
import torch.nn.functional as F
from torchvision.models import vgg16, vgg16_bn

from src.model.quantize import (QuantConfig, accumulator_bound, bfv_plain_modulus, calibrate,
                                centered_mod, conv_accumulate, export_encoded,
                                fixed_point_multiplier, folded_conv_params, conv_blocks,
                                load_encoded, quantize_input, quantize_model, run_features_int)

T30 = bfv_plain_modulus(30)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = vgg16(weights=None, num_classes=10).eval()
    x = torch.randn(4, 3, 32, 32)
    ranges = calibrate(model, [x], percentile=100)
    return model, x, ranges


def test_plain_modulus_is_batching_prime():
    assert bfv_plain_modulus(16) == 65537
    for bits in (20, 30, 32):
        t = bfv_plain_modulus(bits)
        assert t >= 2 ** bits and t % (2 * 16384) == 1
        assert all(t % p for p in range(2, 2000))


def test_centered_mod():
    t = 17
    v = torch.arange(-40, 40)
    r = centered_mod(v, t)
    assert (r > -t / 2).all() and (r <= t // 2).all()
    assert ((r - v) % t == 0).all()


def test_fixed_point_multiplier():
    m = torch.tensor([1e-5, 0.0123, 0.5, 0.9999, 3.7])
    M, shift = fixed_point_multiplier(m)
    assert torch.allclose(M.double() / 2.0 ** shift.double(), m.double(), rtol=1e-6)


def test_bound_is_tight_and_holds():
    torch.manual_seed(1)
    w = torch.randint(-3, 4, (4, 3))
    for signed in (False, True):
        x_max = 2
        values = range(-x_max, x_max + 1) if signed else range(0, x_max + 1)
        xs = torch.tensor(list(itertools.product(values, repeat=4)))
        worst = (xs @ w).abs().amax(0)
        assert torch.equal(worst, accumulator_bound(w, x_max, signed))


def test_integer_conv_is_exact(setup):
    model, x, ranges = setup
    encoded = quantize_model(model, ranges, QuantConfig(plain_modulus=T30))
    layer = encoded["layers"][0]
    x_q = quantize_input(encoded, x)
    acc, out_hw = conv_accumulate(layer, x_q)
    weight = layer["weight_q"].t().reshape(64, 3, 3, 3).double()
    ref = F.conv2d(x_q.double(), weight, layer["bias_q"].double(), padding=1)
    assert torch.equal(acc.transpose(1, 2).reshape(ref.shape), ref.long())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_path_matches_cpu(setup):
    model, x, ranges = setup
    for t in (T30, 65537):          # 65537 wraps, so centered_mod is exercised too
        encoded = quantize_model(model, ranges, QuantConfig(plain_modulus=t))
        stats_cpu, stats_gpu = {}, {}
        cpu = run_features_int(encoded, x, stats=stats_cpu)
        gpu = run_features_int(encoded, x.cuda(), stats=stats_gpu)
        assert torch.equal(cpu, gpu.cpu())
        assert stats_cpu == stats_gpu


def test_int8_tracks_fp32(setup):
    model, x, ranges = setup
    encoded = quantize_model(model, ranges, QuantConfig(plain_modulus=T30))
    assert encoded["fits_plain_modulus"]
    stats = {}
    out = run_features_int(encoded, x, stats=stats)
    ref = model.features(x).double()
    assert sum(s["wrapped"] for s in stats.values()) == 0
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0)
    assert cos > 0.98


def test_small_t_wraps_and_is_flagged(setup):
    model, x, ranges = setup
    encoded = quantize_model(model, ranges, QuantConfig(plain_modulus=257))
    assert not encoded["fits_plain_modulus"]
    stats = {}
    run_features_int(encoded, x, stats=stats)
    assert sum(s["wrapped"] for s in stats.values()) > 0


def test_batchnorm_is_folded():
    torch.manual_seed(0)
    model = vgg16_bn(weights=None, num_classes=10)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-1, 1)
            m.running_var.uniform_(0.5, 2)
            m.weight.data.uniform_(0.5, 2)
            m.bias.data.uniform_(-1, 1)
    model.eval()
    block = conv_blocks(model)[0]
    w, b = folded_conv_params(block)
    x = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    ref = block["bn"].double()(block["conv"].double()(x))
    assert torch.allclose(F.conv2d(x, w, b, padding=1), ref, atol=1e-9)


def test_export_round_trip(setup, tmp_path):
    model, x, ranges = setup
    encoded = quantize_model(model, ranges, QuantConfig(plain_modulus=T30))
    path = export_encoded(encoded, tmp_path / "encoded.pt", note="test")
    loaded = load_encoded(path)
    assert loaded["metadata"]["note"] == "test"
    assert torch.equal(run_features_int(loaded, x), run_features_int(encoded, x))
