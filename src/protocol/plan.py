"""What the server should expect: the CNN's matrix products and crypto params.

A ComputationPlan is sent once, after HELLO. It lists every encrypted matrix
product (one per conv layer, optionally the Linear layers too) with its im2col
shape, so the server knows how many LAYER_INPUT messages are coming, which
weights each needs and how many ciphertexts each package should hold.

For layer i, the client sends X'_i (m x n) and expects back Y_i = X'_i W'_i
(m x k). Pooling, ReLU, bias and requantization between layers happen on the
client in plaintext (the basic, non-PIPO protocol; see README.md).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def copy_count(m: int, ring_dim: int) -> int:
    """Copies of a column per ciphertext with copy packing (same rule as the C++)."""
    return ring_dim // m if 0 < m <= ring_dim // 2 else 1


@dataclass(frozen=True)
class LayerSpec:
    index: int                  # position in the plan, 0-based
    name: str                   # module name in the model, e.g. "features.0"
    kind: str                   # "conv" or "linear"
    m: int                      # rows of X' (output pixels; batch size for linear)
    n: int                      # cols of X' = rows of W' (C_in * kh * kw)
    k: int                      # cols of W' (output channels / features)
    input_shape: tuple = ()     # activation shape entering the layer, e.g. (1, 3, 224, 224)
    output_shape: tuple = ()    # shape after the layer
    copy_pack: bool = False     # inputs are copy packed (weights need copy_rows = m)

    def copies(self, ring_dim: int) -> int:
        return copy_count(self.m, ring_dim) if self.copy_pack else 1

    def chunks(self, ring_dim: int) -> int:
        return _ceil_div(self.m, ring_dim)

    def input_ciphertexts(self, ring_dim: int) -> int:
        return self.n * self.chunks(ring_dim)

    def result_ciphertexts(self, ring_dim: int) -> int:
        return _ceil_div(self.k, self.copies(ring_dim)) * self.chunks(ring_dim)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["input_shape"], d["output_shape"] = list(self.input_shape), list(self.output_shape)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LayerSpec":
        return cls(**{**d, "input_shape": tuple(d.get("input_shape", ())),
                      "output_shape": tuple(d.get("output_shape", ()))})


@dataclass(frozen=True)
class ComputationPlan:
    layers: tuple = ()           # LayerSpec, in the order they will be sent
    model: str = ""              # free-form label, e.g. "vgg16" or "vgg16-pruned-0.5"
    extra: dict = field(default_factory=dict)  # anything else worth logging

    @property
    def num_matmuls(self) -> int:
        return len(self.layers)

    def total_input_ciphertexts(self, ring_dim: int) -> int:
        return sum(layer.input_ciphertexts(ring_dim) for layer in self.layers)

    def total_result_ciphertexts(self, ring_dim: int) -> int:
        return sum(layer.result_ciphertexts(ring_dim) for layer in self.layers)

    def to_dict(self) -> dict:
        return {"model": self.model, "num_matmuls": self.num_matmuls,
                "layers": [layer.to_dict() for layer in self.layers], "extra": self.extra}

    @classmethod
    def from_dict(cls, d: dict) -> "ComputationPlan":
        layers = tuple(LayerSpec.from_dict(layer) for layer in d["layers"])
        if d.get("num_matmuls", len(layers)) != len(layers):
            raise ValueError("num_matmuls does not match the number of layers")
        if [layer.index for layer in layers] != list(range(len(layers))):
            raise ValueError("layer indices must be 0, 1, 2, ... in order")
        return cls(layers, d.get("model", ""), d.get("extra", {}))


def plan_from_model(model, input_shape=(1, 3, 224, 224), ring_dim: int | None = None,
                    include_linear: bool = False, label: str = "") -> ComputationPlan:
    """Build the plan from a (possibly pruned) torch model.

    Uses src.model.conv_layers, so shapes come from a real forward pass and
    follow any pruning. With ``ring_dim``, layers with m <= N/2 are marked for
    copy packing. Linear layers (m = batch size) are added after the convs
    when ``include_linear`` is set. Needs torch.
    """
    from torch import nn

    from src.model.im2col import matrix_shape
    from src.model.model import conv_layers

    layers = []
    for name, conv, in_shape, out_shape in conv_layers(model, input_shape):
        m, n, k = matrix_shape(conv, in_shape)
        copy = ring_dim is not None and copy_count(m, ring_dim) > 1
        layers.append(LayerSpec(len(layers), name, "conv", m, n, k,
                                 tuple(in_shape), tuple(out_shape), copy))
    if include_linear:
        batch = input_shape[0]
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                copy = ring_dim is not None and copy_count(batch, ring_dim) > 1
                layers.append(LayerSpec(len(layers), name, "linear", batch, module.in_features,
                                        module.out_features, (batch, module.in_features),
                                        (batch, module.out_features), copy))
    return ComputationPlan(tuple(layers), label or type(model).__name__.lower())
