"""The client's plaintext steps in NumPy, matching src.model.quantize / im2col bit for bit.

Everything the deployment client does outside HE is here: quantizing the
image, im2col of the kept columns of X', the centered mod-t view of a
decrypted result, ReLU, max-pool, integer requantization, and the fp32 head
(adaptive average pool + classifier). Nothing imports torch.

The integer steps give exactly the same int64 values as the torch functions
they mirror (tests/test_deploy.py checks each one):

    quantize_input   src.model.quantize.quantize_input
    im2col_columns   benchmark.bench_client.im2col_columns (src.model.im2col.im2col)
    centered_mod     src.model.quantize.centered_mod
    finish_layer     src.model.quantize.finish_layer (ReLU, max_pool2d, requantize)

The head runs in float32, as the torch model does, so its logits agree with
the torch path to float32 rounding (the summation order differs).
"""

from __future__ import annotations

import math
import mmap

import numpy as np

# Pads max-pool windows; below any accumulator value (|acc| < t/2 < 2**62).
_NEG = np.iinfo(np.int64).min // 2


def _pair(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def output_size(height, width, kernel_size, stride=1, padding=0, dilation=1):
    """Spatial output size (H_out, W_out) of a convolution (src.model.im2col.output_size)."""
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = map(_pair, (kernel_size, stride, padding, dilation))
    return ((height + 2 * ph - dh * (kh - 1) - 1) // sh + 1,
            (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1)


# ---- Input -----------------------------------------------------------------

def normalize_image(image_u8: np.ndarray, mean, std) -> np.ndarray:
    """uint8 HWC (or NHWC) image, already resized and cropped -> normalized float32 NCHW.

    The same as torchvision's ToTensor + Normalize. For camera frames; the
    dataset samples from export_client are already normalized.
    """
    x = np.asarray(image_u8)
    if x.ndim == 3:
        x = x[None]
    x = x.astype(np.float32) / np.float32(255)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def quantize_input(first_layer: dict, x: np.ndarray) -> np.ndarray:
    """Normalized float image batch [N, 3, H, W] -> int64 input of the first conv."""
    q = first_layer["input_qmax"]
    v = np.round(np.asarray(x, dtype=np.float64) / first_layer["input_scale"])
    return np.clip(v, -q, q).astype(np.int64)


# ---- im2col ----------------------------------------------------------------

def im2col(x: np.ndarray, kernel_size, stride=1, padding=0, dilation=1) -> np.ndarray:
    """X' of shape [N, M, K] from x [N, C_in, H, W], laid out like src.model.im2col.im2col.

    column k = ci * (kh * kw) + i * kw + j, row m = oh * W_out + ow.
    """
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = map(_pair, (kernel_size, stride, padding, dilation))
    n, c_in, h, w = x.shape
    out_h, out_w = output_size(h, w, (kh, kw), (sh, sw), (ph, pw), (dh, dw))
    padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    patches = np.empty((n, c_in, kh, kw, out_h, out_w), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            top, left = i * dh, j * dw
            patches[:, :, i, j] = padded[:, :, top:top + sh * (out_h - 1) + 1:sh,
                                         left:left + sw * (out_w - 1) + 1:sw]
    return patches.reshape(n, c_in * kh * kw, out_h * out_w).transpose(0, 2, 1)


def im2col_columns(x_q: np.ndarray, layer: dict, columns: np.ndarray) -> np.ndarray:
    """X'[:, columns] of one image as a contiguous int64 [M, len(columns)] matrix.

    Column k of X' is input channel k // (kh*kw), so only the channels the
    requested (sorted) columns touch are unfolded, as in bench_client.
    """
    taps = layer["kernel_size"][0] * layer["kernel_size"][1]
    lo, hi = int(columns[0]) // taps, int(columns[-1]) // taps + 1
    patches = im2col(x_q[:, lo:hi], layer["kernel_size"], layer["stride"], layer["padding"],
                     layer["dilation"])[0]
    return np.ascontiguousarray(patches[:, np.asarray(columns) - lo * taps], dtype=np.int64)


def matrix_to_feature_map(y: np.ndarray, out_hw) -> np.ndarray:
    """Y [N, M, C] -> [N, C, H_out, W_out]."""
    return y.transpose(0, 2, 1).reshape(y.shape[0], y.shape[2], *out_hw)


# ---- After decryption ------------------------------------------------------

def centered_mod(v: np.ndarray, t: int) -> np.ndarray:
    """v mod t in (-t/2, t/2], what BFV decrypts to."""
    r = np.remainder(v, t)
    return np.where(r > t // 2, r - t, r)


def max_pool2d(x: np.ndarray, kernel_size, stride=None, padding=0, dilation=1,
               ceil_mode=False) -> np.ndarray:
    """torch.nn.functional.max_pool2d on an int64 [N, C, H, W] array (same output size rules)."""
    (kh, kw), (ph, pw), (dh, dw) = map(_pair, (kernel_size, padding, dilation))
    sh, sw = _pair(stride if stride not in (None, []) else kernel_size)
    n, c, h, w = x.shape

    def out_len(size, k, s, p, d):
        span = size + 2 * p - d * (k - 1) - 1
        out = (-(-span // s) if ceil_mode else span // s) + 1
        if ceil_mode and (out - 1) * s >= size + p:   # last window must start inside the input
            out -= 1
        return out

    out_h, out_w = out_len(h, kh, sh, ph, dh), out_len(w, kw, sw, pw, dw)
    need_h = (out_h - 1) * sh + dh * (kh - 1) + 1
    need_w = (out_w - 1) * sw + dw * (kw - 1) + 1
    padded = np.full((n, c, max(need_h, h + 2 * ph), max(need_w, w + 2 * pw)), _NEG, dtype=x.dtype)
    padded[:, :, ph:ph + h, pw:pw + w] = x
    out = None
    for i in range(kh):
        for j in range(kw):
            top, left = i * dh, j * dw
            win = padded[:, :, top:top + sh * (out_h - 1) + 1:sh, left:left + sw * (out_w - 1) + 1:sw]
            out = win.copy() if out is None else np.maximum(out, win, out=out)
    return out


def requantize(layer: dict, v: np.ndarray) -> np.ndarray:
    """Integer v >= 0 [N, C, H, W] in accumulator units -> next layer's int64 input."""
    M = layer["requant_multiplier"].reshape(1, -1, 1, 1)
    shift = layer["requant_shift"].reshape(1, -1, 1, 1)
    out = (v * M + (np.int64(1) << (shift - 1))) >> shift
    return np.clip(out, 0, layer["output_qmax"])


def finish_layer(layer: dict, acc: np.ndarray, last: bool) -> np.ndarray:
    """ReLU, max-pool, then requantize (or, for the last conv, dequantize to float64)."""
    v = acc
    if layer["relu"]:
        v = np.maximum(v, 0)
    if layer["pool"] is not None:
        p = layer["pool"]
        v = max_pool2d(v, p["kernel_size"], p["stride"], p["padding"], p["dilation"],
                       p["ceil_mode"])
    if last:
        return v.astype(np.float64) * layer["output_scale"].astype(np.float64).reshape(1, -1, 1, 1)
    if not layer["relu"]:
        raise NotImplementedError("requantize expects a ReLU before the next conv")
    return requantize(layer, v)


# ---- fp32 head ---------------------------------------------------------------

def adaptive_avg_pool2d(x: np.ndarray, output_size) -> np.ndarray:
    """torch.nn.functional.adaptive_avg_pool2d (same bin edges) on float32 [N, C, H, W]."""
    out_h, out_w = _pair(output_size)
    n, c, h, w = x.shape
    if (out_h, out_w) == (h, w):
        return x
    if h % out_h == 0 and w % out_w == 0:
        return x.reshape(n, c, out_h, h // out_h, out_w, w // out_w).mean(axis=(3, 5), dtype=np.float32)
    out = np.empty((n, c, out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        r0, r1 = (i * h) // out_h, math.ceil((i + 1) * h / out_h)
        for j in range(out_w):
            c0, c1 = (j * w) // out_w, math.ceil((j + 1) * w / out_w)
            out[:, :, i, j] = x[:, :, r0:r1, c0:c1].mean(axis=(2, 3), dtype=np.float32)
    return out


def _drop_rows(weight, r0: int, r1: int) -> None:
    """Release the pages of rows r0:r1 of a memory-mapped weight from this process's RSS.

    The file stays in the page cache (reclaimable, outside RSS), so a later
    pass re-reads it cheaply. Without this every touched page of a mapped
    classifier stays resident until the mapping is closed.
    """
    mm = getattr(weight, "_mmap", None)
    if mm is None or not hasattr(mm, "madvise") or not hasattr(mmap, "MADV_DONTNEED"):
        return
    row_bytes = weight.strides[0]
    base = weight.offset % mmap.ALLOCATIONGRANULARITY      # where the array starts in the mapping
    start = (base + r0 * row_bytes) // mmap.PAGESIZE * mmap.PAGESIZE
    stop = min(len(mm), base + r1 * row_bytes)
    if stop > start:
        mm.madvise(mmap.MADV_DONTNEED, start, stop - start)


def linear(x: np.ndarray, weight: np.ndarray, bias, row_scale=None, block_rows: int = 256):
    """x [N, in] @ weight.T + bias in float32, reading weight [out, in] in blocks of rows.

    weight may be float32, float16 or int8 (then row_scale [out] dequantizes it).
    Each block is converted to float32 on its own, and when weight is
    memory-mapped (load_client_model's default) each block's pages are
    released after use, so the classifier never holds more than one block
    (block_rows x in_features float32: 24.5 MiB for VGG16's first FC layer).
    """
    x = np.asarray(x, dtype=np.float32)
    out_features = weight.shape[0]
    y = np.empty((x.shape[0], out_features), dtype=np.float32)
    for r0 in range(0, out_features, block_rows):
        w = np.array(weight[r0:r0 + block_rows], dtype=np.float32)
        _drop_rows(weight, r0, r0 + block_rows)
        if row_scale is not None:
            w *= np.asarray(row_scale[r0:r0 + block_rows], dtype=np.float32)[:, None]
        y[:, r0:r0 + block_rows] = x @ w.T
        del w
    if bias is not None:
        y += np.asarray(bias, dtype=np.float32)
    return y


def run_head(head: dict, features: np.ndarray) -> np.ndarray:
    """avgpool + flatten + classifier on the dequantized features -> float32 logits."""
    x = features.astype(np.float32)
    if head.get("avgpool") is not None:
        x = adaptive_avg_pool2d(x, head["avgpool"])
    x = x.reshape(x.shape[0], -1)
    for op in head["classifier"]:
        if op["op"] == "linear":
            x = linear(x, op["weight"], op.get("bias"), op.get("row_scale"))
        elif op["op"] == "relu":
            x = np.maximum(x, np.float32(0))
        else:
            raise ValueError(f"unknown head op {op['op']!r}")
    return x
