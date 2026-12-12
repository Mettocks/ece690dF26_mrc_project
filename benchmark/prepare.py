"""Turn one checkpoint into what the benchmark's client and server processes need.

For each model this does, with the project's own code:

1. load the checkpoint (src.pruning.checkpoint.load_any: training checkpoint,
   save_pruned checkpoint or bare state_dict; compacted or masked),
2. calibrate and encode its conv layers for BFV (src.model.quantize), the same
   way scripts/he_encode_model.ipynb does,
3. find the rows of each W' that are all zero after quantization. A zero row
   multiplies a column of X' that contributes nothing, so the client does not
   encrypt that column and the server drops the row (the client ciphertexts
   HE-PEx saves; src.pruning.he_cost counts the same rows),
4. build the ComputationPlan (src.protocol.plan_from_model) with n = rows kept.

The server bundle is a ServerModel (scripts/start_server.py) with the
compacted W'. The client bundle has everything the client needs between
layers (input scale, bias, requantization, pooling) and the kept rows, but no
weights.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from src.model.quantize import (QuantConfig, bfv_plain_modulus, calibrate, quantize_model)
from src.protocol import plan_from_model
from src.pruning.checkpoint import load_any
from src.pruning.he_cost import model_cost, totals

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Encoded layer fields the client never needs (they are the server's weights).
SERVER_ONLY = ("weight_q", "weight_scale", "acc_bound")


# ---- Data ---------------------------------------------------------------------

def cifar_transform(image_size: int):
    """The evaluation transform of he_encode_model.ipynb / vgg16_train_baseline.ipynb."""
    from torchvision import transforms
    return transforms.Compose([transforms.Resize(round(image_size * 256 / 224)),
                               transforms.CenterCrop(image_size), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def load_images(data: str, root, image_size: int, calib_samples: int, images: int, seed: int = 0):
    """(calibration batch, test images, test labels, description).

    data="cifar100": calibration images from the CIFAR-100 training split and
    benchmark images from the test split, picked with the same seeded
    generator as he_encode_model.ipynb (calibration first, then evaluation).
    data="fake": random tensors, only to check the pipeline runs.
    """
    if data == "fake":
        g = torch.Generator().manual_seed(seed)
        calib = torch.randn(calib_samples, 3, image_size, image_size, generator=g)
        x = torch.randn(images, 3, image_size, image_size, generator=g)
        return calib, x, torch.full((images,), -1, dtype=torch.long), "random tensors (--data fake)"
    if data != "cifar100":
        raise ValueError(f"unknown data source {data!r}")
    from pathlib import Path

    from torchvision import datasets
    if root is None or not (Path(root) / "cifar-100-python").is_dir():
        raise FileNotFoundError(
            f"CIFAR-100 not found under {root!r}: pass --data-root pointing at the folder that "
            "holds cifar-100-python/ (torchvision layout), or --data fake for a dry run")
    tf = cifar_transform(image_size)
    train = datasets.CIFAR100(root, train=True, transform=tf, download=False)
    test = datasets.CIFAR100(root, train=False, transform=tf, download=False)
    g = torch.Generator().manual_seed(seed)
    calib_idx = torch.randperm(len(train), generator=g)[:calib_samples].tolist()
    test_idx = torch.randperm(len(test), generator=g)[:images].tolist()
    calib = torch.stack([train[i][0] for i in calib_idx])
    x = torch.stack([test[i][0] for i in test_idx])
    y = torch.tensor([test[i][1] for i in test_idx])
    return calib, x, y, f"CIFAR-100 test images {test_idx}"


# ---- Model ----------------------------------------------------------------------

def load_model(path, device="cpu"):
    """(model in eval mode, arch, checkpoint config) via load_any."""
    return load_any(path, device=device)


def checkpoint_image_size(config: dict, default: int = 224) -> int:
    for key in ("image_size", "input_size"):
        if key in config:
            return int(config[key])
    shape = config.get("input_shape")
    if shape:
        return int(shape[-1])
    return default


@torch.no_grad()
def encode(model, calib: torch.Tensor, plain_modulus: int, act_bits=8, weight_bits=8,
           percentile=99.99, batch_size=32, device="cpu"):
    """calibrate + quantize_model, as in he_encode_model.ipynb."""
    model = model.to(device)
    batches = [calib[i:i + batch_size].to(device) for i in range(0, len(calib), batch_size)]
    ranges = calibrate(model, batches, percentile=percentile)
    config = QuantConfig(act_bits=act_bits, weight_bits=weight_bits, plain_modulus=plain_modulus)
    model.cpu()
    return quantize_model(model, ranges, config)


def kept_rows(weight_q: torch.Tensor, skip_zero_rows: bool = True) -> torch.Tensor:
    """Indices of the rows of W' (K x C) the client encrypts."""
    K = weight_q.shape[0]
    if not skip_zero_rows:
        return torch.arange(K)
    rows = torch.nonzero(weight_q.ne(0).any(dim=1)).flatten()
    return rows if len(rows) else torch.zeros(1, dtype=torch.long)   # keep the product well-formed


def build_plan(model, encoded, image_size: int, ring_dim: int, label: str, kept: dict):
    """plan_from_model, with n of each layer reduced to its kept rows."""
    plan = plan_from_model(model, (1, 3, image_size, image_size), ring_dim=ring_dim, label=label)
    names = [layer["name"] for layer in encoded["layers"]]
    if [spec.name for spec in plan.layers] != names:
        raise ValueError(f"plan layers {[s.name for s in plan.layers]} differ from the encoded "
                         f"conv layers {names}")
    layers = tuple(dataclasses.replace(spec, n=len(kept[spec.name])) for spec in plan.layers)
    return dataclasses.replace(plan, layers=layers)


def prepare(name: str, checkpoint, calib: torch.Tensor, image_size: int | None, ring_dim: int,
            t_bits: int, skip_zero_rows: bool = True, device="cpu", act_bits=8, weight_bits=8):
    """Everything for one model. Returns a dict with model, encoded, plan, bundles, counts."""
    model, arch, config = load_model(checkpoint)
    size = image_size or checkpoint_image_size(config)
    plain_modulus = 65537 if t_bits == 16 else bfv_plain_modulus(t_bits, ring_dim)
    encoded = encode(model, calib, plain_modulus, act_bits, weight_bits, device=device)

    kept = {layer["name"]: kept_rows(layer["weight_q"], skip_zero_rows) for layer in encoded["layers"]}
    plan = build_plan(model, encoded, size, ring_dim, name, kept)

    server_layers = {}
    for layer in encoded["layers"]:
        W = layer["weight_q"][kept[layer["name"]]].to(torch.int64).contiguous()
        server_layers[layer["name"]] = {"W": W, "acc_bound": int(layer["acc_bound_max"])}
    client_layers = []
    for layer in encoded["layers"]:
        entry = {k: v for k, v in layer.items() if k not in SERVER_ONLY}
        entry["kept_rows"] = kept[layer["name"]]
        client_layers.append(entry)

    dense = totals(model_cost(model, (1, 3, size, size), ring_dim, skip_zeros=False))
    pruned = totals(model_cost(model, (1, 3, size, size), ring_dim, skip_zeros=True))
    counts = {
        "input_cts_all_rows": dense["input_cts"],
        "he_cost_input_cts": pruned["input_cts"],
        "he_cost_ct_pt_mults": pruned["ct_pt_mults"],
        "he_cost_result_cts": pruned["result_cts"],
        "plan_input_cts": plan.total_input_ciphertexts(ring_dim),
        "plan_result_cts": plan.total_result_ciphertexts(ring_dim),
        "conv_params": sum(int(m.weight.numel()) for m in model.features.modules()
                           if isinstance(m, torch.nn.Conv2d)),
        "conv_nonzero": sum(int(m.weight.count_nonzero()) for m in model.features.modules()
                            if isinstance(m, torch.nn.Conv2d)),
    }
    return {
        "name": name, "arch": arch, "image_size": size, "plain_modulus": plain_modulus,
        "t_bits": math.log2(plain_modulus), "fits_plain_modulus": encoded["fits_plain_modulus"],
        "model": model, "encoded": encoded, "plan": plan, "counts": counts,
        "server_bundle": {"plain_modulus": plain_modulus, "label": name, "layers": server_layers},
        "client_bundle": {"plain_modulus": plain_modulus, "layers": client_layers,
                          "plan": plan.to_dict()},
    }
