"""im2col: turn a Conv2d into one matrix multiplication.

For a convolution with input x of shape [C_in, H, W], kernel kh x kw and
C_out output channels, im2col builds

    X' (input matrix)   shape [M, K]   M = H_out * W_out  (one row per output pixel)
                                       K = C_in * kh * kw (one column per kernel tap)
    W' (weight matrix)  shape [K, C]   C = C_out          (one column per filter)

so that the convolution is  Y = X' @ W' + b,  with Y of shape [M, C].
Column c of Y is output channel c flattened row-major, so reshaping Y.T to
[C_out, H_out, W_out] gives back the normal conv output.

Indexing (the same as torch's Conv2d weight layout and F.unfold):
    row    m = oh * W_out + ow
    column k = ci * (kh * kw) + i * kw + j
    X'[m, k] = x_padded[ci, oh * stride_h + i * dilation_h, ow * stride_w + j * dilation_w]
    W'[k, co] = weight[co, ci, i, j]

This is the [M, K] x [K, C] layout used by Ye et al.'s rotation-free packing
(see src/HEMatMul/README.md): the client encrypts columns of X', the server
holds W' in plaintext.

Every function takes a batch dimension N in front, so X' is [N, M, K] and Y is
[N, M, C]. Grouped convolutions are not supported (VGG16 does not use them).
"""

import torch
from torch import nn
import torch.nn.functional as F


def _pair(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def _check_conv(conv):
    if conv.groups != 1:
        raise NotImplementedError("im2col here supports groups=1 only")
    if conv.padding_mode != "zeros":
        raise NotImplementedError("im2col here supports zero padding only")
    if isinstance(conv.padding, str):
        raise NotImplementedError("use explicit integer padding, not 'same' or 'valid'")


def output_size(height, width, kernel_size, stride=1, padding=0, dilation=1):
    """Spatial output size (H_out, W_out) of a convolution."""
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = map(_pair, (kernel_size, stride, padding, dilation))
    out_h = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    out_w = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return out_h, out_w


def im2col(x, kernel_size, stride=1, padding=0, dilation=1):
    """Build the input matrix X' of shape [N, M, K] from x of shape [N, C_in, H, W].

    Written out with explicit kernel-tap slicing so the layout is easy to read;
    it gives exactly the same numbers as F.unfold(...).transpose(1, 2).
    """
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = map(_pair, (kernel_size, stride, padding, dilation))
    n, c_in, h, w = x.shape
    out_h, out_w = output_size(h, w, (kh, kw), (sh, sw), (ph, pw), (dh, dw))
    padded = F.pad(x, (pw, pw, ph, ph))

    # patches[n, ci, i, j, oh, ow] = padded[n, ci, oh*sh + i*dh, ow*sw + j*dw]
    patches = x.new_empty((n, c_in, kh, kw, out_h, out_w))
    for i in range(kh):
        for j in range(kw):
            top, left = i * dh, j * dw
            patches[:, :, i, j] = padded[:, :,
                                         top:top + sh * (out_h - 1) + 1:sh,
                                         left:left + sw * (out_w - 1) + 1:sw]
    # [N, C_in*kh*kw, H_out*W_out] -> [N, M, K]
    return patches.reshape(n, c_in * kh * kw, out_h * out_w).transpose(1, 2)


def weight_matrix(conv):
    """Build the weight matrix W' of shape [K, C_out] from a Conv2d."""
    _check_conv(conv)
    return conv.weight.reshape(conv.out_channels, -1).t()


def conv_matrices(conv, x):
    """Return (X', W', bias, (H_out, W_out)) for applying conv to x."""
    _check_conv(conv)
    columns = im2col(x, conv.kernel_size, conv.stride, conv.padding, conv.dilation)
    out_hw = output_size(x.shape[-2], x.shape[-1], conv.kernel_size, conv.stride,
                         conv.padding, conv.dilation)
    return columns, weight_matrix(conv), conv.bias, out_hw


def matrix_to_feature_map(y, out_hw):
    """Reshape Y [N, M, C_out] back to the conv layout [N, C_out, H_out, W_out]."""
    return y.transpose(1, 2).reshape(y.shape[0], y.shape[2], *out_hw)


def conv2d_im2col(conv, x):
    """Compute conv(x) as one matrix multiplication X' @ W' + b."""
    columns, weights, bias, out_hw = conv_matrices(conv, x)
    y = columns @ weights
    if bias is not None:
        y = y + bias
    return matrix_to_feature_map(y, out_hw)


def matrix_shape(conv, input_shape):
    """(M, K, C) of the im2col product for one sample, without building it."""
    _check_conv(conv)
    out_h, out_w = output_size(input_shape[-2], input_shape[-1], conv.kernel_size,
                               conv.stride, conv.padding, conv.dilation)
    kh, kw = _pair(conv.kernel_size)
    return out_h * out_w, conv.in_channels * kh * kw, conv.out_channels


class Im2ColConv2d(nn.Module):
    """Drop-in replacement for a Conv2d that runs as an im2col matmul.

    It shares the original layer's parameters, so it is only a different way
    of computing the same layer.
    """

    def __init__(self, conv):
        super().__init__()
        _check_conv(conv)
        self.conv = conv

    def forward(self, x):
        return conv2d_im2col(self.conv, x)


def to_im2col(model):
    """Replace every Conv2d in model, in place, with Im2ColConv2d. Returns model."""
    for name, child in model.named_children():
        if isinstance(child, nn.Conv2d):
            setattr(model, name, Im2ColConv2d(child))
        else:
            to_im2col(child)
    return model
