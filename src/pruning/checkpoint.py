"""Save and load pruned models.

Channel pruning changes layer shapes, so a pruned state_dict no longer loads
into a stock torchvision model. A checkpoint therefore stores the base
architecture name plus the state_dict; ``load_pruned`` builds the base model
and resizes every Conv2d / BatchNorm2d / Linear to the shapes in the
state_dict before loading it. Masked (same-shape) pruners load the same way.

Checkpoint layout (a dict saved with torch.save, safe for weights_only=True):
    format       int, CHECKPOINT_FORMAT
    arch         str, a key of ARCHITECTURES
    num_classes  int
    state_dict   the pruned model's state_dict
    metadata     dict of plain Python values/tensors (pruner, ratios, metrics, ...)
"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import vgg11, vgg11_bn, vgg16, vgg16_bn

CHECKPOINT_FORMAT = 1
ARCHITECTURES = {"vgg16": vgg16, "vgg16_bn": vgg16_bn, "vgg11": vgg11, "vgg11_bn": vgg11_bn}


def _resized(module: nn.Module, prefix: str, state_dict: dict) -> nn.Module:
    """A copy of module's type with the shapes found in state_dict (or module itself)."""
    weight = state_dict.get(prefix + "weight")
    has_bias = (prefix + "bias") in state_dict
    if isinstance(module, nn.Conv2d) and weight is not None and weight.shape != module.weight.shape:
        return nn.Conv2d(weight.shape[1] * module.groups, weight.shape[0], module.kernel_size,
                         stride=module.stride, padding=module.padding, dilation=module.dilation,
                         groups=module.groups, bias=has_bias, padding_mode=module.padding_mode)
    if isinstance(module, nn.Linear) and weight is not None and weight.shape != module.weight.shape:
        return nn.Linear(weight.shape[1], weight.shape[0], bias=has_bias)
    if isinstance(module, nn.BatchNorm2d):
        mean = state_dict.get(prefix + "running_mean")
        size = mean.shape[0] if mean is not None else (weight.shape[0] if weight is not None else None)
        if size is not None and size != module.num_features:
            return nn.BatchNorm2d(size, eps=module.eps, momentum=module.momentum,
                                  affine=module.affine,
                                  track_running_stats=module.track_running_stats)
    return module


def model_from_state_dict(arch: str, state_dict: dict, num_classes: int = 1000) -> nn.Module:
    """Build ``arch`` with layers resized to match state_dict, then load it (strict)."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch!r}; add it to ARCHITECTURES")
    model = ARCHITECTURES[arch](weights=None, num_classes=num_classes)
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            prefix = f"{parent_name}.{name}." if parent_name else f"{name}."
            new = _resized(child, prefix, state_dict)
            if new is not child:
                setattr(parent, name, new)
    model.load_state_dict(state_dict)
    return model.eval()


def save_pruned(path, model: nn.Module, arch: str = "vgg16", **metadata) -> Path:
    """Save model (pruned or not) with metadata; creates parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_classes = [m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": CHECKPOINT_FORMAT, "arch": arch, "num_classes": num_classes,
                "state_dict": state_dict, "metadata": metadata}, path)
    return path


def load_any(path, device="cpu"):
    """Load a VGG model from any checkpoint this project writes.

    Accepts a save_pruned checkpoint, a training checkpoint ({"model": state_dict,
    "config": {...}, ...}, as written by scripts/vgg16_train_baseline.ipynb), or a
    bare state_dict. Pruned (smaller) shapes and the number of classes are taken
    from the state_dict; "_bn" is added to the architecture if it has BatchNorm.

    Returns (model in eval mode, arch, config) where config is the training
    config or save_pruned metadata ({} for a bare state_dict).
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = {}
    if isinstance(checkpoint, dict) and checkpoint.get("format") == CHECKPOINT_FORMAT \
            and "arch" in checkpoint:
        arch, state_dict = checkpoint["arch"], checkpoint["state_dict"]
        config = checkpoint.get("metadata", {})
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        arch, state_dict = "vgg16", checkpoint["model"]
        config = checkpoint.get("config", {}) or {}
    elif isinstance(checkpoint, dict) and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        arch, state_dict = "vgg16", checkpoint
    else:
        raise ValueError(f"{path}: not a recognized checkpoint")
    if any(k.endswith("running_mean") for k in state_dict) and not arch.endswith("_bn"):
        arch += "_bn"
    linears = [k for k in state_dict if k.startswith("classifier") and k.endswith("weight")]
    num_classes = state_dict[linears[-1]].shape[0]
    model = model_from_state_dict(arch, state_dict, num_classes).to(device)
    return model, arch, config


def load_pruned(path, device="cpu", with_metadata: bool = False):
    """Load a checkpoint written by save_pruned; returns model (and metadata)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unsupported checkpoint format {checkpoint.get('format')}")
    model = model_from_state_dict(checkpoint["arch"], checkpoint["state_dict"],
                                  checkpoint["num_classes"]).to(device)
    return (model, checkpoint["metadata"]) if with_metadata else model
