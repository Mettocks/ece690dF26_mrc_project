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
    """HE-PEx (prune, permute, pack, expand) for the im2col packing in src/HEMatMul.

    HE-PEx prunes weights, permutes channels so the zeros cluster into whole
    HE tiles, drops tiles that are almost empty, and then restores ("expands")
    the pruned weights inside the tiles that survive, because those tiles are
    computed anyway. Here a tile is what the packer (Ye et al.) encodes as one
    plaintext: one row k of W' (one kernel tap of one input channel) times one
    group of ``copies`` output channels (see src/pruning/he_cost.py). A whole
    zero row of W' is one client ciphertext (per chunk) that never has to be
    encrypted.

    Steps, per conv layer, in ``prune()``:

    1. prune:   local magnitude pruning; the ``ratio`` smallest |w| of the layer.
    2. permute: balanced k-means on output channels so that channels with the
                same zero rows land in the same group of ``copies`` (fewer
                nonzero tiles). The permutation is applied to the layer's
                filters and to whatever consumes them (BatchNorm, the next
                conv's input channels, or the first Linear's columns), so the
                network computes exactly the same function.
    3. pack:    remove tiles whose fraction of pruned weights is above
                ``tile_threshold``, then rows above ``row_threshold``, then the
                weakest remaining rows until ``row_ratio`` of the rows are gone
                (the client-ciphertext budget).
    4. expand:  un-prune every weight inside a surviving tile (original value).

    The result has the original layer shapes, with zeros; masks are kept in
    ``self.masks`` (name -> (C_out, C_in*kh*kw) bool) and held fixed during
    ``finetune``. ``stage_costs`` holds he_cost.layer_cost rows after each
    step, so the effect of every step on ciphertext counts can be inspected.
    """

    STAGES = ("dense", "prune", "permute", "pack", "expand")

    def __init__(self, model: nn.Module, ratios: list[float] | None = None,
                 row_ratios: list[float] | None = None, input_shape=None,
                 ring_dim: int | None = None, copy_pack: bool = True,
                 tile_threshold: float = 0.938, row_threshold: float = 1.0,
                 permute: bool = True, expand: bool = True, permute_iters: int = 20,
                 norm: int = 1):
        super().__init__(model)
        from src.pruning import he_cost
        self.input_shape = he_cost.INPUT_SHAPE if input_shape is None else tuple(input_shape)
        self.ring_dim = he_cost.RING_DIM if ring_dim is None else ring_dim
        self.copy_pack = copy_pack
        self.tile_threshold = tile_threshold
        self.row_threshold = row_threshold
        self.permute = permute
        self.expand = expand
        self.permute_iters = permute_iters
        self.norm = norm
        n = len(self.conv_layers())
        self._ratios = [0.0] * n
        self._row_ratios = [0.0] * n
        self.masks: dict[str, torch.Tensor] = {}
        self.permutations: dict[str, torch.Tensor] = {}
        self.stage_costs: dict[str, list[dict]] = {}
        self._hooks = []
        if ratios is not None or row_ratios is not None:
            self.set_pruning_ratios(ratios if ratios is not None else [0.0] * n, row_ratios)

    # ---- Ratios -------------------------------------------------------------

    def set_pruning_ratios(self, ratios: list[float], row_ratios: list[float] | None = None):
        """Per conv (forward order): weight ratio for step 1, row ratio for step 3."""
        n = len(self.conv_layers())
        row_ratios = [0.0] * n if row_ratios is None else row_ratios
        for label, values in (("ratios", ratios), ("row_ratios", row_ratios)):
            if len(values) != n:
                raise ValueError(f"Expected {n} {label} (one per conv), got {len(values)}")
            if any(not 0 <= r < 1 for r in values):
                raise ValueError(f"{label} must be in [0, 1)")
        self._ratios = [float(r) for r in ratios]
        self._row_ratios = [float(r) for r in row_ratios]

    def get_pruning_ratios(self) -> list[float]:
        return list(self._ratios)

    def get_row_ratios(self) -> list[float]:
        return list(self._row_ratios)

    def set_uniform_ratio(self, ratio: float, row_ratio: float = 0.0, skip_first: bool = False):
        n = len(self._ratios)
        ratios, rows = [ratio] * n, [row_ratio] * n
        if skip_first:
            ratios[0] = rows[0] = 0.0
        self.set_pruning_ratios(ratios, rows)

    # ---- Step 1: prune --------------------------------------------------------

    @staticmethod
    def magnitude_mask(weight: torch.Tensor, ratio: float) -> torch.Tensor:
        """Keep-mask removing the round(ratio * numel) smallest |w| (ties by index)."""
        flat = weight.detach().abs().flatten()
        n_drop = round(ratio * flat.numel())
        keep = torch.ones_like(flat, dtype=torch.bool)
        if n_drop:
            keep[flat.argsort(stable=True)[:n_drop]] = False
        return keep.view_as(weight)

    # ---- Step 2: permute ------------------------------------------------------

    @staticmethod
    def _tile_count(mask: torch.Tensor, assign: torch.Tensor, groups: int) -> int:
        union = mask.new_zeros((groups, mask.shape[1]), dtype=torch.float)
        union.index_add_(0, assign, mask.float())
        return int((union > 0).sum())

    @staticmethod
    def _balanced_assign(cost: torch.Tensor, caps: list[int]) -> torch.Tensor:
        """Greedy min-cost assignment of rows of cost (C, G) to groups with capacities."""
        c, g = cost.shape
        assign = torch.full((c,), -1, dtype=torch.long)
        room = list(caps)
        left = c
        for idx in cost.flatten().argsort(stable=True).tolist():
            ch, grp = divmod(idx, g)
            if assign[ch] < 0 and room[grp] > 0:
                assign[ch] = grp
                room[grp] -= 1
                left -= 1
                if left == 0:
                    break
        return assign

    @classmethod
    def channel_permutation(cls, mask: torch.Tensor, size: int, iters: int = 20) -> torch.Tensor:
        """Order of output channels so groups of ``size`` share zero rows.

        Balanced k-means in the spirit of HE-PEx: each channel is its binary
        row mask, a group's centroid is the fraction of its members that are
        nonzero per row, and the cost of a channel in a group is how many rows
        it has that the group mostly does not (the tiles it would add). The
        best grouping seen, starting from the identity, is returned, so the
        number of nonzero tiles never gets worse.
        """
        c = mask.shape[0]
        groups = -(-c // size)
        identity = torch.arange(c)
        if size <= 1 or groups <= 1:
            return identity
        caps = [size] * (groups - 1) + [c - size * (groups - 1)]
        m = mask.float().cpu()
        assign = identity // size
        best_tiles, best = cls._tile_count(m, assign, groups), assign
        for _ in range(iters):
            counts = torch.bincount(assign, minlength=groups).clamp(min=1).float()
            centroid = m.new_zeros((groups, m.shape[1])).index_add_(0, assign, m) / counts[:, None]
            new = cls._balanced_assign(m @ (1 - centroid).t(), caps)
            tiles = cls._tile_count(m, new, groups)
            if tiles < best_tiles:
                best_tiles, best = tiles, new
            if torch.equal(new, assign):
                break
            assign = new
        # Channels of group 0 first, then group 1, ...; original order inside a group.
        return (best * c + identity).argsort()

    @staticmethod
    @torch.no_grad()
    def permute_channels(model: nn.Module, name: str, perm: torch.Tensor):
        """Reorder conv ``name``'s filters and its consumers' inputs (in place)."""
        chain = ChanStructPruner._consumer_chain(model)
        modules = dict(model.named_modules())
        pos = next(i for i, (_, _, m) in enumerate(chain) if m is modules[name])
        conv = chain[pos][2]
        perm = perm.to(conv.weight.device)

        def replace(parent, attr, old, new):
            setattr(parent, attr, new.train(old.training))

        replace(*chain[pos], ChanStructPruner._slice_conv(conv, out_idx=perm))
        for b_parent, b_attr, layer in chain[pos + 1:]:
            if isinstance(layer, nn.BatchNorm2d):
                replace(b_parent, b_attr, layer, ChanStructPruner._slice_bn(layer, perm))
            elif isinstance(layer, nn.Conv2d):
                replace(b_parent, b_attr, layer,
                        ChanStructPruner._slice_conv(layer, in_idx=perm))
                return
            elif isinstance(layer, nn.Linear):
                replace(b_parent, b_attr, layer, ChanStructPruner._slice_linear_inputs(
                    layer, conv.out_channels, perm))
                return
            elif not isinstance(layer, (nn.ReLU, nn.MaxPool2d, nn.AvgPool2d,
                                        nn.AdaptiveAvgPool2d, nn.Dropout, nn.Flatten)):
                raise TypeError(f"Don't know how to permute through {type(layer).__name__}")
        raise ValueError(f"Nothing consumes the output of {name}")

    # ---- Step 3: pack ---------------------------------------------------------

    def pack_mask(self, mask: torch.Tensor, weight: torch.Tensor, copies: int,
                  row_ratio: float) -> torch.Tensor:
        """(G, K) bool of the tiles that survive, given the step-1/2 mask (C, K)."""
        c, k = mask.shape
        groups = -(-c // copies)
        padded_mask = mask.new_zeros((groups * copies, k))
        padded_mask[:c] = mask
        valid = torch.zeros(groups * copies, dtype=torch.bool, device=mask.device)
        valid[:c] = True
        sizes = valid.view(groups, copies).sum(dim=1, keepdim=True).float()
        tile_density = padded_mask.view(groups, copies, k).sum(dim=1).float() / sizes
        tiles = (1 - tile_density) <= self.tile_threshold
        tiles &= tile_density > 0
        # Rows (client ciphertexts): by zero fraction, then by a ratio budget.
        row_density = (tiles.float() * tile_density * sizes).sum(dim=0) / c
        tiles[:, (1 - row_density) > self.row_threshold] = False
        n_drop = round(row_ratio * k)
        rows = tiles.any(dim=0)
        extra = n_drop - int((~rows).sum())
        if extra > 0:
            kept_w = (weight.abs() * (mask & tiles.repeat_interleave(copies, 0)[:c])) ** self.norm
            score = kept_w.sum(dim=0)
            score[~rows] = float("inf")
            tiles[:, score.argsort(stable=True)[:extra]] = False
        return tiles

    # ---- Driver ---------------------------------------------------------------

    @torch.no_grad()
    def prune(self) -> nn.Module:
        from src.pruning.he_cost import conv_packings, layer_cost
        self._remove_hooks()
        pruned = copy.deepcopy(self.model).eval()
        packings = {p.name: p for p in conv_packings(pruned, self.input_shape, self.ring_dim,
                                                       self.copy_pack)}
        names = [name for name, _ in self.conv_layers(pruned)]
        ratios = dict(zip(names, self._ratios))
        row_ratios = dict(zip(names, self._row_ratios))

        def weights():
            return {n: m.weight.detach().reshape(m.out_channels, -1)
                    for n, m in self.conv_layers(pruned)}

        def record(stage, masks):
            self.stage_costs[stage] = [layer_cost(masks[n], packings[n]) for n in names]

        w = weights()
        record("dense", {n: torch.ones_like(w[n], dtype=torch.bool) for n in names})

        # 1. Prune.
        masks = {n: self.magnitude_mask(w[n], ratios[n]) for n in names}
        record("prune", masks)

        # 2. Permute (function preserving), and carry the masks along.
        self.permutations = {}
        if self.permute:
            for i, n in enumerate(names):
                if ratios[n] == 0 and row_ratios[n] == 0:
                    continue
                perm = self.channel_permutation(masks[n], packings[n].copies, self.permute_iters)
                if torch.equal(perm, torch.arange(len(perm))):
                    continue
                self.permutations[n] = perm
                self.permute_channels(pruned, n, perm)
                masks[n] = masks[n][perm.to(masks[n].device)]
                if i + 1 < len(names):
                    nxt = names[i + 1]
                    m = masks[nxt]
                    masks[nxt] = m.view(m.shape[0], len(perm), -1)[:, perm.to(m.device)].reshape(
                        m.shape)
            w = weights()
        record("permute", masks)

        # 3. Pack: tile and row removal.
        tiles = {}
        for n in names:
            p = packings[n]
            if ratios[n] == 0 and row_ratios[n] == 0:
                tiles[n] = torch.ones((p.groups, p.k), dtype=torch.bool, device=masks[n].device)
                continue
            tiles[n] = self.pack_mask(masks[n], w[n], p.copies, row_ratios[n])
            masks[n] = masks[n] & tiles[n].repeat_interleave(p.copies, 0)[:p.c]
        record("pack", masks)

        # 4. Expand: everything inside a surviving tile comes back.
        if self.expand:
            for n in names:
                masks[n] = tiles[n].repeat_interleave(packings[n].copies, 0)[:packings[n].c]
        record("expand", masks)

        self.masks = masks
        self.pruned_model = pruned.eval()
        self.apply_masks()
        return self.pruned_model

    # ---- Masks during training -----------------------------------------------

    @torch.no_grad()
    def apply_masks(self):
        for name, conv in self.conv_layers(self._require_pruned()):
            conv.weight.mul_(self.masks[name].view_as(conv.weight).to(conv.weight.dtype))

    def _remove_hooks(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks = []

    def _install_hooks(self):
        """Zero the gradient of pruned weights, so SGD (with momentum and weight
        decay) leaves them at exactly zero."""
        self._remove_hooks()
        for name, conv in self.conv_layers(self._require_pruned()):
            mask = self.masks[name].view_as(conv.weight).to(conv.weight.dtype)
            self._hooks.append(conv.weight.register_hook(lambda g, m=mask: g * m))

    def finetune(self, *args, **kwargs) -> list[dict]:
        self._install_hooks()
        try:
            return super().finetune(*args, **kwargs)
        finally:
            self._remove_hooks()
            self.apply_masks()

    # ---- Reporting -------------------------------------------------------------

    def summary(self) -> list[dict]:
        """he_cost.layer_cost rows of the final pruned model, with the ratios."""
        self._require_pruned()
        return [{**cost, "ratio": r, "row_ratio": rr, "permuted": cost["name"] in self.permutations}
                for cost, r, rr in zip(self.stage_costs["expand"], self._ratios, self._row_ratios)]

    def stage_totals(self) -> dict[str, dict]:
        """he_cost.totals after every step (dense, prune, permute, pack, expand)."""
        from src.pruning.he_cost import totals
        return {stage: totals(costs) for stage, costs in self.stage_costs.items()}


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
