import pytest
import torch

from src.model.model import DEFAULT_WEIGHTS, INPUT_SHAPE, conv_layers, load_vgg16

VGG16_CONV_SHAPES = [  # (C_in, H_in) -> C_out for a 224x224 input
    (3, 224, 64), (64, 224, 64), (64, 112, 128), (128, 112, 128),
    (128, 56, 256), (256, 56, 256), (256, 56, 256),
    (256, 28, 512), (512, 28, 512), (512, 28, 512),
    (512, 14, 512), (512, 14, 512), (512, 14, 512),
]


def test_architecture():
    model = load_vgg16(pretrained=False)
    assert not model.training
    layers = conv_layers(model)
    assert [(i[1], i[2], c.out_channels) for _, c, i, _ in layers] == VGG16_CONV_SHAPES
    for _, conv, _, out_shape in layers:
        assert conv.kernel_size == (3, 3) and conv.stride == (1, 1) and conv.padding == (1, 1)
    with torch.no_grad():
        assert model(torch.zeros(INPUT_SHAPE)).shape == (1, 1000)


def test_pretrained_weights_load():
    """Needs network access to download.pytorch.org (or a cached copy)."""
    try:
        model = load_vgg16(pretrained=True)
    except Exception as error:  # Offline / blocked download.
        pytest.skip(f"Could not get VGG16 default weights: {error}")
    expected = DEFAULT_WEIGHTS.get_state_dict(progress=False)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, expected[name]), name
    with torch.no_grad():
        assert model(torch.zeros(INPUT_SHAPE)).isfinite().all()
