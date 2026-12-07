"""Pruners for the VGG-style models in src.model.

Every pruner leaves the model it was given untouched and builds a new, pruned
copy (``self.pruned_model``), so several ratios can be tried from the same
baseline. Pruning that removes whole channels rebuilds the layers with smaller
shapes ("compaction"), so the im2col matrices the HE code sees really shrink.
"""

import copy

import torch
from torch import nn


class Pruner:
    """Shared state and training helpers for every pruner.

    Subclasses implement ``prune()``, which must set and return
    ``self.pruned_model``. ``finetune`` and ``evaluate`` then work on it.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.pruned_model = None

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def prune(self) -> nn.Module:
        raise NotImplementedError

    def _require_pruned(self) -> nn.Module:
        if self.pruned_model is None:
            raise RuntimeError("Call prune() first")
        return self.pruned_model

    # ---- Layer bookkeeping --------------------------------------------------

    def conv_layers(self, model: nn.Module | None = None) -> list[tuple[str, nn.Conv2d]]:
        """(name, conv) of every Conv2d, in registration (= forward for VGG) order."""
        model = self.model if model is None else model
        return [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]

    @staticmethod
    def parameter_count(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

    # ---- Training -----------------------------------------------------------

    @staticmethod
    def _run_epoch(model, loader, device, optimizer=None, accumulation_steps=1, desc=None):
        """One pass over loader; trains when an optimizer is given.

        Returns {"loss", "top1", "top5", "samples"} like misc/vgg16_model_train.run_epoch.
        Gradients are summed over accumulation_steps batches and divided by the
        number of samples in the group, so partial final groups are handled.
        A tqdm progress bar is shown when desc is given.
        """
        training = optimizer is not None
        model.train(training)
        loss_sum = top1 = top5 = count = 0.0
        group_samples = 0

        def step():
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(group_samples)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if desc is not None:
                from tqdm.auto import tqdm
                loader = tqdm(loader, desc=desc, leave=False)
            for batch, (images, targets) in enumerate(loader, 1):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite loss; reduce the learning rate")
                if training:
                    loss.backward()
                    group_samples += targets.size(0)
                    if batch % accumulation_steps == 0:
                        step()
                        group_samples = 0
                with torch.no_grad():
                    correct = logits.topk(min(5, logits.size(1)), dim=1).indices.eq(targets[:, None])
                    loss_sum += loss.item()
                    top1 += correct[:, 0].sum().item()
                    top5 += correct.any(dim=1).sum().item()
                    count += targets.size(0)
        if training and group_samples:
            step()
        if count == 0:
            raise ValueError("Empty loader")
        model.eval()
        return {"loss": loss_sum / count, "top1": 100 * top1 / count,
                "top5": 100 * top5 / count, "samples": int(count)}

    def evaluate(self, loader, model: nn.Module | None = None, progress: bool = False) -> dict:
        """Validation metrics of the pruned model (or of ``model`` if given)."""
        model = self._require_pruned() if model is None else model
        return self._run_epoch(model, loader, self.device, desc="eval" if progress else None)

    def finetune(self, train_loader, epochs: int = 1, lr: float = 1e-3, momentum: float = 0.9,
                 weight_decay: float = 1e-4, accumulation_steps: int = 1,
                 val_loader=None, progress: bool = False) -> list[dict]:
        """Recover accuracy of the pruned model with a few epochs of SGD.

        A fresh optimizer is built every call because compaction replaces the
        layers (and so the Parameter objects). Returns per-epoch history.
        """
        model = self._require_pruned()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                                    weight_decay=weight_decay)
        history = []
        for epoch in range(epochs):
            record = {"epoch": epoch + 1,
                      "train": self._run_epoch(
                          model, train_loader, self.device, optimizer, accumulation_steps,
                          desc=f"finetune {epoch + 1}/{epochs}" if progress else None)}
            if val_loader is not None:
                record["val"] = self.evaluate(val_loader, progress=progress)
            history.append(record)
        return history

    def retrain(self, *args, **kwargs):
        """Placeholder for pruning-aware retraining (e.g. iterative prune/train
        or mask-preserving training for unstructured pruners)."""
        raise NotImplementedError


# Standard Channel-Structured pruning using importance as a metric
class ChanStructPruner(Pruner):
    """Remove whole output channels (filters) of each Conv2d by Ln-norm importance.

    One ratio per conv layer, in forward order. Pruning output channel j of a
    conv also removes channel j from what consumes it: the following BatchNorm
    (if any) and the input channels of the next conv, or, for the last conv,
    the matching columns of the first Linear layer after flattening.
    Importance is computed from the original (unpruned) weights of each layer.
    """

    def __init__(self, model: nn.Module, ratios: list[float] | None = None, norm: int = 1):
        super().__init__(model)
        self.norm = norm
        self._ratios = [0.0] * len(self.conv_layers())
        self.keep_indices: dict[str, torch.Tensor] = {}
        if ratios is not None:
            self.set_pruning_ratios(ratios)

    def set_pruning_ratios(self, ratios: list[float]):
        convs = self.conv_layers()
        if len(ratios) != len(convs):
            raise ValueError(f"Expected {len(convs)} ratios (one per conv), got {len(ratios)}")
        for (name, conv), ratio in zip(convs, ratios):
            if not 0 <= ratio < 1:
                raise ValueError(f"{name}: ratio {ratio} not in [0, 1)")
            if conv.groups != 1:
                raise ValueError(f"{name}: grouped convolutions are not supported")
        self._ratios = [float(r) for r in ratios]

    def get_pruning_ratios(self) -> list[float]:
        return list(self._ratios)

    def set_uniform_ratio(self, ratio: float, skip_first: bool = False):
        """Same ratio for every conv; optionally keep the first conv intact."""
        ratios = [ratio] * len(self._ratios)
        if skip_first:
            ratios[0] = 0.0
        self.set_pruning_ratios(ratios)

    def channel_importance(self, conv: nn.Conv2d) -> torch.Tensor:
        """Score per output channel; larger means more important. Override for other metrics."""
        return conv.weight.detach().flatten(1).norm(p=self.norm, dim=1)

    def select_channels(self, conv: nn.Conv2d, ratio: float) -> torch.Tensor:
        """Sorted indices of the output channels to keep."""
        n_keep = max(1, conv.out_channels - round(ratio * conv.out_channels))
        keep = self.channel_importance(conv).topk(n_keep).indices
        return keep.sort().values

    @staticmethod
    def _consumer_chain(model: nn.Module) -> list[tuple[nn.Module, str, nn.Module]]:
        """Leaf layers in forward order as (parent, attribute name, module).

        Assumes a feed-forward model whose registration order is the forward
        order (true for torchvision VGG: features, avgpool, classifier).
        """
        chain = []
        for parent in model.modules():
            for attr, child in parent.named_children():
                if len(list(child.children())) == 0:
                    chain.append((parent, attr, child))
        return chain

    @staticmethod
    def _slice_conv(conv: nn.Conv2d, out_idx=None, in_idx=None) -> nn.Conv2d:
        out_idx = torch.arange(conv.out_channels, device=conv.weight.device) if out_idx is None else out_idx
        in_idx = torch.arange(conv.in_channels, device=conv.weight.device) if in_idx is None else in_idx
        new = nn.Conv2d(len(in_idx), len(out_idx), conv.kernel_size, stride=conv.stride,
                        padding=conv.padding, dilation=conv.dilation, bias=conv.bias is not None,
                        padding_mode=conv.padding_mode, device=conv.weight.device,
                        dtype=conv.weight.dtype)
        new.weight.copy_(conv.weight[out_idx][:, in_idx])
        if conv.bias is not None:
            new.bias.copy_(conv.bias[out_idx])
        return new

    @staticmethod
    def _slice_bn(bn: nn.BatchNorm2d, idx) -> nn.BatchNorm2d:
        new = nn.BatchNorm2d(len(idx), eps=bn.eps, momentum=bn.momentum, affine=bn.affine,
                             track_running_stats=bn.track_running_stats,
                             device=bn.weight.device if bn.affine else None)
        if bn.affine:
            new.weight.copy_(bn.weight[idx])
            new.bias.copy_(bn.bias[idx])
        if bn.track_running_stats:
            new.running_mean.copy_(bn.running_mean[idx])
            new.running_var.copy_(bn.running_var[idx])
            new.num_batches_tracked.copy_(bn.num_batches_tracked)
        return new

    @staticmethod
    def _slice_linear_inputs(linear: nn.Linear, channels: int, idx) -> nn.Linear:
        """Keep the columns that a flattened (C, H, W) tensor's channels idx map to."""
        if linear.in_features % channels:
            raise ValueError("Linear input size is not a multiple of the conv channels")
        spatial = linear.in_features // channels
        cols = (idx[:, None] * spatial + torch.arange(spatial, device=idx.device)).flatten()
        new = nn.Linear(len(cols), linear.out_features, bias=linear.bias is not None,
                        device=linear.weight.device, dtype=linear.weight.dtype)
        new.weight.copy_(linear.weight[:, cols])
        if linear.bias is not None:
            new.bias.copy_(linear.bias)
        return new

    @torch.no_grad()
    def prune(self) -> nn.Module:
        """Build and return a compacted copy of self.model with the set ratios."""
        pruned = copy.deepcopy(self.model).eval()
        chain = self._consumer_chain(pruned)
        conv_positions = [i for i, (_, _, m) in enumerate(chain) if isinstance(m, nn.Conv2d)]
        original = dict(self.conv_layers())  # Importance always from the unpruned weights.
        conv_names = [name for name, _ in self.conv_layers()]
        self.keep_indices = {}

        in_idx = None  # Input channels kept for the current conv (from the previous one).
        for k, (pos, ratio) in enumerate(zip(conv_positions, self._ratios)):
            parent, attr, conv = chain[pos]
            name = conv_names[k]
            out_idx = (self.select_channels(original[name], ratio) if ratio > 0 else None)
            if out_idx is not None:
                self.keep_indices[name] = out_idx
            if out_idx is not None or in_idx is not None:
                setattr(parent, attr, self._slice_conv(conv, out_idx, in_idx))
            in_idx = out_idx
            if out_idx is None:
                continue

            # Propagate the removed channels to the layers that consume them.
            end = conv_positions[k + 1] if k + 1 < len(conv_positions) else len(chain)
            for b_parent, b_attr, layer in chain[pos + 1:end]:
                if isinstance(layer, nn.BatchNorm2d):
                    setattr(b_parent, b_attr, self._slice_bn(layer, out_idx))
                elif isinstance(layer, nn.Linear):
                    setattr(b_parent, b_attr,
                            self._slice_linear_inputs(layer, conv.out_channels, out_idx))
                    break
                elif not isinstance(layer, (nn.ReLU, nn.MaxPool2d, nn.AvgPool2d,
                                            nn.AdaptiveAvgPool2d, nn.Dropout, nn.Flatten)):
                    raise TypeError(f"Don't know how to propagate channel pruning "
                                    f"through {type(layer).__name__}")
            else:
                if k + 1 == len(conv_positions):
                    raise ValueError("Last conv was pruned but no Linear consumes it")

        self.pruned_model = pruned.eval()
        return self.pruned_model

    def summary(self) -> list[dict]:
        """Per-conv channel counts before/after pruning."""
        pruned = self._require_pruned()
        return [{"name": name, "ratio": ratio, "out_before": before.out_channels,
                 "out_after": after.out_channels, "in_after": after.in_channels}
                for (name, before), (_, after), ratio in zip(
                    self.conv_layers(), self.conv_layers(pruned), self._ratios)]


# Based on HE-PEx: https://arxiv.org/pdf/2207.03384
class PrunePermutePackPruner(Pruner):
    def __init__(self, model):
        super().__init__(model)

    # def set_pruning_ratios(self, ratios: list[float]):
    #     pass

    # def get_pruning_ratios(self) -> list[float]:
    #     pass

    @torch.no_grad()
    def prune(self):
        raise NotImplementedError


# Based on Hunter: https://dl.acm.org/doi/10.1145/3488932.3517401
class HEStructuredPruner(Pruner):
    def __init__(self, model):
        super().__init__(model)

    # def set_pruning_ratios(self, ratios: list[float]):
    #     pass

    # def get_pruning_ratios(self) -> list[float]:
    #     pass

    @torch.no_grad()
    def prune(self):
        raise NotImplementedError
