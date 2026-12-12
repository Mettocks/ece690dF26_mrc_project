"""Integer encoding of a VGG-style model's conv layers for BFV.

BFV computes on integers mod the plaintext modulus t, so every conv layer that
goes through HE needs integer inputs X'_q and integer weights W'_q, and the
whole accumulated product

    acc = X'_q @ W'_q  (+ bias_q, if the server adds it)

must stay in the centered range (-t/2, t/2). OpenFHE's packed encoding
decrypts to that range, so anything larger silently wraps mod t. It is the
accumulation, not the operands, that has to fit.

Scheme (post-training, static, symmetric):

* weights: per-output-channel symmetric, w_q = round(w / s_w[c]),
  |w_q| <= 2**(weight_bits-1) - 1.
* activations: one scale per layer input, calibrated on real data.
  Inputs after a ReLU are unsigned, x_q in [0, 2**act_bits - 1]. The first
  layer sees the normalized image, which is signed:
  x_q in [-(2**(act_bits-1)-1), 2**(act_bits-1)-1].
* bias: integer in the accumulator's scale, b_q = round(b / (s_x * s_w[c])).
* between layers (client side, in plaintext, integers only):
  ReLU -> MaxPool -> requantize. Requantize multiplies by
  s_x * s_w[c] / s_x_next, done as a fixed-point multiplier and rounding
  right shift, (v * M_c + 2**(shift-1)) >> shift, like gemmlowp / TFLite.
  ReLU and max-pool commute with a positive rescale, so all three run on
  integers.

The last conv layer's output is dequantized to float and handed to the fp32
avgpool + classifier (FC layers stay out of HE for now).

The accumulator bound is checked two ways:
* guaranteed: for each output channel, the largest |acc| any input in the
  quantized range can produce: x_max * max(sum of positive w_q, sum of
  |negative w_q|) for unsigned inputs, x_max * ||w_q||_1 for signed inputs,
  plus |b_q|. If this is < t/2 for every channel, no input can wrap.
* observed: the largest |acc| seen on calibration / evaluation data.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from src.model.im2col import im2col, matrix_to_feature_map, output_size, weight_matrix

ENCODED_FORMAT = 1


@dataclass
class QuantConfig:
    act_bits: int = 8
    weight_bits: int = 8
    plain_modulus: int = 65537
    act_percentile: float = 99.99   # clip activation ranges at this percentile (100 = max)
    bias_in_he: bool = True         # count the bias toward the accumulator bound
    # Optional per-layer overrides: {conv_name: (act_bits, weight_bits)}
    per_layer_bits: dict = field(default_factory=dict)

    def bits_for(self, name):
        return self.per_layer_bits.get(name, (self.act_bits, self.weight_bits))


# --------------------------------------------------------------------------
# Model structure
# --------------------------------------------------------------------------

def conv_blocks(model: nn.Module):
    """Split model.features into conv blocks: Conv2d [BatchNorm2d] [ReLU] [MaxPool2d]*.

    Returns a list of dicts with keys name, conv, bn, relu, pool (None when
    absent). BatchNorm (vgg16_bn) is folded into the conv when quantizing.
    """
    features = model.features
    blocks, current = [], None
    for name, module in features.named_children():
        full = f"features.{name}"
        if isinstance(module, nn.Conv2d):
            current = {"name": full, "conv": module, "bn": None, "relu": False, "pool": None}
            blocks.append(current)
        elif current is None:
            raise ValueError(f"{full} ({type(module).__name__}) comes before the first conv")
        elif isinstance(module, nn.BatchNorm2d):
            current["bn"] = module
        elif isinstance(module, nn.ReLU):
            current["relu"] = True
        elif isinstance(module, nn.MaxPool2d):
            if current["pool"] is not None:
                raise NotImplementedError("two pools after one conv")
            current["pool"] = module
        elif isinstance(module, (nn.Dropout, nn.Identity)):
            continue
        else:
            raise NotImplementedError(f"{full}: {type(module).__name__} is not supported")
    return blocks


def folded_conv_params(block):
    """(weight, bias) of the conv with any following BatchNorm folded in, float64 on CPU."""
    conv, bn = block["conv"], block["bn"]
    weight = conv.weight.detach().cpu().double()
    bias = (conv.bias.detach().cpu().double() if conv.bias is not None
            else torch.zeros(conv.out_channels, dtype=torch.float64))
    if bn is not None:
        gamma = bn.weight.detach().cpu().double() if bn.affine else torch.ones_like(bias)
        beta = bn.bias.detach().cpu().double() if bn.affine else torch.zeros_like(bias)
        scale = gamma / torch.sqrt(bn.running_var.detach().cpu().double() + bn.eps)
        weight = weight * scale.view(-1, 1, 1, 1)
        bias = (bias - bn.running_mean.detach().cpu().double()) * scale + beta
    return weight, bias


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

@torch.no_grad()
def calibrate(model: nn.Module, batches, percentile: float = 99.99, max_samples: int = 2_000_000):
    """Record the |input| range of every conv in model.features.

    batches: iterable of input tensors (already normalized). Returns
    {conv_name: range} where range is the given percentile of |x| over all
    batches (percentile=100 gives the max). Samples at most max_samples values
    per batch per layer to keep memory bounded.
    """
    model.eval()
    blocks = conv_blocks(model)
    samples = {b["name"]: [] for b in blocks}
    maxima = {b["name"]: 0.0 for b in blocks}
    hooks = []
    gen = torch.Generator().manual_seed(0)
    for block in blocks:
        def hook(module, inputs, output, name=block["name"]):
            x = inputs[0].detach().abs().flatten().float()
            maxima[name] = max(maxima[name], x.max().item())
            if x.numel() > max_samples:
                x = x[torch.randint(0, x.numel(), (max_samples,), generator=gen)]
            samples[name].append(x)
        hooks.append(block["conv"].register_forward_hook(hook))
    try:
        device = next(model.parameters()).device
        for x in batches:
            model(x.to(device))
    finally:
        for h in hooks:
            h.remove()
    ranges = {}
    for name, xs in samples.items():
        if percentile >= 100:
            ranges[name] = maxima[name]
        else:
            all_x = torch.cat(xs)
            ranges[name] = torch.quantile(all_x[:16_000_000], percentile / 100).item()
    return ranges


@torch.no_grad()
def calibrate_output(model: nn.Module, batches):
    """Max of the features output (after the last ReLU/pool), for reference."""
    device = next(model.parameters()).device
    return max(model.features(x.to(device)).abs().max().item() for x in batches)


# --------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------

def _qmax(bits, signed):
    return 2 ** (bits - 1) - 1 if signed else 2 ** bits - 1


def fixed_point_multiplier(m: torch.Tensor, bits: int = 24):
    """Write each positive real m as M * 2**-shift with 2**(bits-1) <= M < 2**bits."""
    m = m.double()
    exponent = torch.floor(torch.log2(m)).long() + 1          # m = f * 2**exponent, f in [0.5, 1)
    shift = bits - exponent                                    # M = m * 2**shift
    M = torch.round(m * torch.pow(2.0, shift.double())).long()
    overflow = M >= 2 ** bits                                  # rounding up to 2**bits
    M = torch.where(overflow, M // 2, M)
    shift = torch.where(overflow, shift - 1, shift)
    if (shift < 1).any():
        raise ValueError("requantization multiplier too large for a right shift")
    return M, shift


def accumulator_bound(w_q: torch.Tensor, x_max: int, signed_input: bool, bias_q=None):
    """Largest |X'_q @ W'_q (+ b_q)| any input in range can give, per output channel.

    w_q: [K, C] integer weight matrix.
    """
    w = w_q.long()
    if signed_input:
        bound = x_max * w.abs().sum(0)
    else:
        pos = w.clamp(min=0).sum(0)
        neg = (-w).clamp(min=0).sum(0)
        bound = x_max * torch.maximum(pos, neg)
    if bias_q is not None:
        bound = bound + bias_q.abs()
    return bound


def quantize_model(model: nn.Module, ranges: dict, config: QuantConfig, out_range=None):
    """Encode every conv layer of model.features to integers.

    ranges: {conv_name: input |x| range} from calibrate(). Returns the encoded
    model as a plain dict (see export_encoded), whose "layers" list is in
    forward order.
    """
    blocks = conv_blocks(model)
    layers = []
    for i, block in enumerate(blocks):
        name, conv = block["name"], block["conv"]
        act_bits, weight_bits = config.bits_for(name)
        signed_input = i == 0
        x_qmax = _qmax(act_bits, signed_input)
        s_x = max(ranges[name], 1e-12) / x_qmax

        weight, bias = folded_conv_params(block)
        w_mat = weight.reshape(conv.out_channels, -1).t()            # [K, C], im2col layout
        w_qmax = _qmax(weight_bits, True)
        s_w = w_mat.abs().amax(0).clamp(min=1e-12) / w_qmax          # [C]
        w_q = torch.round(w_mat / s_w).clamp(-w_qmax, w_qmax).long()
        acc_scale = s_x * s_w                                        # real value of one acc unit
        b_q = torch.round(bias / acc_scale).long()

        bound = accumulator_bound(w_q, x_qmax, signed_input, b_q if config.bias_in_he else None)
        layer = {
            "name": name,
            "in_channels": conv.in_channels, "out_channels": conv.out_channels,
            "kernel_size": tuple(conv.kernel_size), "stride": tuple(conv.stride),
            "padding": tuple(conv.padding), "dilation": tuple(conv.dilation),
            "relu": block["relu"],
            "pool": None if block["pool"] is None else {
                "kernel_size": block["pool"].kernel_size, "stride": block["pool"].stride,
                "padding": block["pool"].padding, "dilation": block["pool"].dilation,
                "ceil_mode": block["pool"].ceil_mode},
            "act_bits": act_bits, "weight_bits": weight_bits,
            "signed_input": signed_input, "input_qmax": x_qmax,
            "input_scale": float(s_x), "weight_scale": s_w.float(),
            "weight_q": w_q.to(torch.int32),        # [K, C] = W' for the HE packer
            "bias_q": b_q,                          # [C], in accumulator units
            "acc_bound": bound,                     # [C], guaranteed |acc| bound
            "acc_bound_max": int(bound.max()),
        }
        layers.append(layer)

    # Requantization from layer i's accumulator to layer i+1's input.
    for i, layer in enumerate(layers):
        acc_scale = layer["input_scale"] * layer["weight_scale"].double()
        if i + 1 < len(layers):
            nxt = layers[i + 1]
            M, shift = fixed_point_multiplier(acc_scale / nxt["input_scale"])
            layer["requant_multiplier"], layer["requant_shift"] = M, shift
            layer["output_qmax"] = nxt["input_qmax"]
        else:
            layer["requant_multiplier"] = layer["requant_shift"] = None
            layer["output_qmax"] = None
            layer["output_scale"] = acc_scale.float()   # dequantize: real = acc * scale

    t = config.plain_modulus
    return {
        "format": ENCODED_FORMAT,
        "config": {**asdict(config), "per_layer_bits": {k: list(v) for k, v in
                                                        config.per_layer_bits.items()}},
        "plain_modulus": t,
        "layers": layers,
        "fits_plain_modulus": all(2 * l["acc_bound_max"] < t for l in layers),
    }


# --------------------------------------------------------------------------
# Integer execution
# --------------------------------------------------------------------------

def quantize_input(encoded, x: torch.Tensor) -> torch.Tensor:
    """Normalized float image batch -> int64 input of the first conv."""
    first = encoded["layers"][0]
    q = first["input_qmax"]
    return torch.round(x.double() / first["input_scale"]).clamp(-q, q).long()


def centered_mod(v: torch.Tensor, t: int) -> torch.Tensor:
    """What BFV decrypts v to: v mod t in (-t/2, t/2]."""
    r = torch.remainder(v, t)
    return torch.where(r > t // 2, r - t, r)


def conv_accumulate(layer, x_q: torch.Tensor):
    """X'_q @ W'_q + b_q in int64; returns ([N, M, C] accumulator, (H_out, W_out)).

    This is exactly the product the HE server computes (when the bias is added
    in HE); x_q is [N, C_in, H, W] int64.
    """
    columns = im2col(x_q, layer["kernel_size"], layer["stride"], layer["padding"],
                     layer["dilation"])                                  # [N, M, K] int64
    acc = columns @ layer["weight_q"].long()                             # [N, M, C] int64
    acc = acc + layer["bias_q"]
    out_hw = output_size(x_q.shape[-2], x_q.shape[-1], layer["kernel_size"], layer["stride"],
                         layer["padding"], layer["dilation"])
    return acc, out_hw


# float64 holds every integer below 2**53 exactly, so a float64 conv whose
# partial sums all stay below that is bit-exact whatever the summation order.
_FLOAT64_EXACT = 2 ** 53


def conv_accumulate_float(layer, x_q: torch.Tensor):
    """Same result as conv_accumulate, as [N, C, H_out, W_out] int64, via a float64 conv.

    For CUDA, which has no int64 matmul or conv kernels. Every partial sum is
    an integer no larger than the layer's guaranteed bound, far below 2**53,
    so the float64 result is exact; it is checked to be integral as a guard
    against an inexact (FFT / Winograd) conv algorithm.
    """
    w_q = layer["weight_q"]
    if layer["acc_bound_max"] + int(layer["bias_q"].abs().max()) >= _FLOAT64_EXACT:
        raise ValueError(f"{layer['name']}: accumulator bound too large for an exact float64 conv")
    weight = w_q.t().reshape(layer["out_channels"], layer["in_channels"], *layer["kernel_size"])
    acc = nn.functional.conv2d(x_q.double(), weight.to(x_q.device, torch.float64), None,
                               layer["stride"], layer["padding"], layer["dilation"])
    if not torch.equal(acc, acc.round()):
        raise RuntimeError(f"{layer['name']}: float64 conv was not exact")
    return acc.long() + layer["bias_q"].to(x_q.device).view(1, -1, 1, 1)


def requantize(layer, v: torch.Tensor) -> torch.Tensor:
    """Integer v >= 0 ([N, C, H, W], acc units) -> next layer's input, integers only."""
    M = layer["requant_multiplier"].to(v.device).view(1, -1, 1, 1)
    shift = layer["requant_shift"].to(v.device).view(1, -1, 1, 1)
    out = (v * M + (1 << (shift - 1))) >> shift
    return out.clamp(0, layer["output_qmax"])


def _maxpool(layer, x):
    p = layer["pool"]
    return nn.functional.max_pool2d(x, p["kernel_size"], p["stride"], p["padding"],
                                    p["dilation"], ceil_mode=p["ceil_mode"])


@torch.no_grad()
def run_features_int(encoded, x: torch.Tensor, simulate_he: bool = True, stats: dict = None):
    """Run model.features on integers; returns the float features output.

    x is a normalized float image batch. On CPU every conv runs as an int64
    im2col matmul; on CUDA as an exact float64 conv (conv_accumulate_float),
    which gives the same integers. ReLU, max-pool and requantization run on
    integers, on x's device. With
    simulate_he, each accumulator is reduced mod t to the centered range, as
    BFV decryption would, so an overflow shows up as an accuracy loss instead
    of being hidden by int64. stats, if given, collects per layer the largest
    observed |acc| and the number of wrapped values.
    """
    t = encoded["plain_modulus"]
    x_q = quantize_input(encoded, x)
    layers = encoded["layers"]
    for i, layer in enumerate(layers):
        if x_q.is_cuda:
            acc = conv_accumulate_float(layer, x_q)                   # [N, C, H, W]
        else:
            acc, out_hw = conv_accumulate(layer, x_q)
            acc = matrix_to_feature_map(acc, out_hw)                  # [N, C, H, W]
        if stats is not None:
            s = stats.setdefault(layer["name"], {"max_abs_acc": 0, "wrapped": 0, "values": 0})
            s["max_abs_acc"] = max(s["max_abs_acc"], int(acc.abs().max()))
            s["wrapped"] += int((2 * acc.abs() >= t).sum())
            s["values"] += acc.numel()
        if simulate_he:
            acc = centered_mod(acc, t)
        x_q = finish_layer(layer, acc, last=i + 1 == len(layers))
    return x_q


def finish_layer(layer, acc: torch.Tensor, last: bool) -> torch.Tensor:
    """What the client does after a conv: ReLU, max-pool, then requantize (or dequantize).

    acc is the layer's integer accumulator X'_q W'_q + b_q as [N, C, H, W]
    (after BFV decryption, centered mod t). Returns the next layer's int64
    input, or for the last layer the float64 features output.
    """
    v = acc
    if layer["relu"]:
        v = v.clamp(min=0)
    if layer["pool"] is not None:
        v = _maxpool(layer, v.double()).long()                    # max_pool2d has no int64 CPU kernel
    if last:
        return v.double() * layer["output_scale"].to(v.device, torch.float64).view(1, -1, 1, 1)
    if not layer["relu"]:
        raise NotImplementedError("requantize expects a ReLU before the next conv")
    return requantize(layer, v)


@torch.no_grad()
def forward_int(model: nn.Module, encoded, x: torch.Tensor, simulate_he=True, stats=None):
    """Logits with integer conv layers and the model's own fp32 avgpool + classifier."""
    x = x.to(next(model.parameters()).device)
    feats = run_features_int(encoded, x, simulate_he, stats).float()
    feats = model.avgpool(feats)
    return model.classifier(torch.flatten(feats, 1))


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def export_encoded(encoded, path, **metadata):
    """Save the encoded model with torch.save (loads with weights_only=True)."""
    torch.save({**encoded, "metadata": metadata}, path)
    return path


def load_encoded(path):
    encoded = torch.load(path, map_location="cpu", weights_only=True)
    if encoded.get("format") != ENCODED_FORMAT:
        raise ValueError(f"{path}: unsupported encoded format {encoded.get('format')}")
    return encoded


def bound_report(encoded):
    """One row per layer: K, bits, guaranteed |acc| bound and log2 of it vs t."""
    t = encoded["plain_modulus"]
    rows = []
    for layer in encoded["layers"]:
        k = layer["weight_q"].shape[0]
        bound = layer["acc_bound_max"]
        rows.append({
            "layer": layer["name"], "K": k, "C": layer["weight_q"].shape[1],
            "act_bits": layer["act_bits"], "weight_bits": layer["weight_bits"],
            "acc_bound": bound, "bound_bits": math.log2(2 * bound + 1),
            "fits_t": 2 * bound < t,
        })
    return rows


def min_plain_modulus_bits(encoded, observed: dict = None):
    """Smallest log2(t) that holds the guaranteed (or observed) accumulator range."""
    if observed:
        worst = max(s["max_abs_acc"] for s in observed.values())
    else:
        worst = max(l["acc_bound_max"] for l in encoded["layers"])
    return math.ceil(math.log2(2 * worst + 1))


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in small:                      # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def bfv_plain_modulus(bits: int, ring_dim: int = 16384) -> int:
    """Smallest prime t >= 2**bits with t = 1 mod 2*ring_dim (needed for batching)."""
    step = 2 * ring_dim
    t = -(-(1 << bits) // step) * step + 1
    while not _is_prime(t):
        t += step
    return t
