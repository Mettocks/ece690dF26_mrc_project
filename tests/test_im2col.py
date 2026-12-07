"""im2col must reproduce torch's Conv2d exactly, layer by layer and end to end."""

import copy

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from src.model.im2col import (Im2ColConv2d, conv2d_im2col, conv_matrices, im2col,
                              matrix_shape, to_im2col, weight_matrix)
from src.model.model import INPUT_SHAPE, conv_layers, load_vgg16


@pytest.fixture(scope="module")
def vgg():
    # Random weights: the im2col identity does not depend on weight values,
    # and this keeps the tests offline. test_model.py covers pretrained loading.
    torch.manual_seed(0)
    return load_vgg16(pretrained=False)


def test_tiny_example_by_hand():
    # 1 channel 3x3 input, 2x2 kernel, no padding: 4 output pixels, 4 taps.
    x = torch.arange(1., 10.).reshape(1, 1, 3, 3)
    columns = im2col(x, kernel_size=2)
    expected = torch.tensor([[1., 2., 4., 5.],
                             [2., 3., 5., 6.],
                             [4., 5., 7., 8.],
                             [5., 6., 8., 9.]])
    assert torch.equal(columns[0], expected)


@pytest.mark.parametrize("kernel,stride,padding,dilation", [
    (3, 1, 1, 1), (3, 2, 1, 1), (1, 1, 0, 1), (5, 2, 2, 1), ((3, 2), (2, 1), (0, 1), (2, 1)),
])
def test_im2col_matches_unfold(kernel, stride, padding, dilation):
    x = torch.randn(2, 3, 11, 9, dtype=torch.float64)
    ours = im2col(x, kernel, stride, padding, dilation)
    reference = F.unfold(x, kernel, dilation=dilation, padding=padding, stride=stride).transpose(1, 2)
    assert torch.equal(ours, reference)


@pytest.mark.parametrize("kernel,stride,padding,dilation,bias", [
    (3, 1, 1, 1, True), (3, 2, 0, 1, False), (1, 1, 0, 1, True), ((3, 5), (1, 2), (2, 1), (1, 2), True),
])
def test_conv_matches_torch(kernel, stride, padding, dilation, bias):
    conv = nn.Conv2d(4, 6, kernel, stride, padding, dilation, bias=bias).double()
    x = torch.randn(2, 4, 13, 10, dtype=torch.float64)
    torch.testing.assert_close(conv2d_im2col(conv, x), conv(x), rtol=1e-12, atol=1e-12)


def test_every_vgg16_conv_layer(vgg):
    x = torch.randn(INPUT_SHAPE)
    activations = {}
    # Clone: VGG's ReLU(inplace=True) overwrites the conv output after the hook.
    hooks = [module.register_forward_hook(
                 lambda m, inputs, out, name=name:
                     activations.__setitem__(name, (inputs[0].clone(), out.clone())))
             for name, module in vgg.named_modules() if isinstance(module, nn.Conv2d)]
    with torch.no_grad():
        vgg(x)
    for h in hooks:
        h.remove()

    layers = conv_layers(vgg)
    assert len(layers) == 13
    for name, conv, in_shape, out_shape in layers:
        layer_input, layer_output = activations[name]
        with torch.no_grad():
            columns, weights, bias, out_hw = conv_matrices(conv, layer_input)
            m, k, c = matrix_shape(conv, in_shape)
            assert columns.shape == (1, m, k) and weights.shape == (k, c)
            assert (m, c) == (out_shape[2] * out_shape[3], out_shape[1])
            result = conv2d_im2col(conv, layer_input)
        torch.testing.assert_close(result, layer_output, rtol=1e-4, atol=1e-4, msg=name)


def test_vgg16_end_to_end(vgg):
    x = torch.randn(2, *INPUT_SHAPE[1:])
    im2col_vgg = to_im2col(copy.deepcopy(vgg))
    assert sum(isinstance(m, Im2ColConv2d) for m in im2col_vgg.modules()) == 13
    assert not any(isinstance(m, nn.Conv2d) and not isinstance(p, Im2ColConv2d)
                   for p in im2col_vgg.modules() for m in p.children())
    with torch.no_grad():
        torch.testing.assert_close(im2col_vgg(x), vgg(x), rtol=1e-3, atol=1e-3)


def test_vgg16_end_to_end_float64(vgg):
    model = copy.deepcopy(vgg).double()
    x = torch.randn(1, *INPUT_SHAPE[1:], dtype=torch.float64)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(to_im2col(model)(x), expected, rtol=1e-10, atol=1e-10)


def test_weight_matrix_layout():
    conv = nn.Conv2d(2, 3, 2, bias=False)
    w = weight_matrix(conv)
    assert w.shape == (2 * 2 * 2, 3)
    # Column co is filter co flattened as (ci, i, j).
    assert torch.equal(w[:, 1], conv.weight[1].flatten())
    assert w[1 * 4 + 0 * 2 + 1, 2] == conv.weight[2, 1, 0, 1]
