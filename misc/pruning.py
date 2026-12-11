"""Physical L1 channel/unit pruning for sequential, non-BN torchvision VGGs."""

import copy
import math

import torch
from torch import nn


def _keep_outputs(layer, ratio, selected):
    count = layer.weight.shape[0]
    removed = round(ratio * count) if selected else 0
    if removed >= count:
        raise ValueError("Every selected layer must retain at least one output")
    if not removed:
        return torch.arange(count, device=layer.weight.device)
    # Rank on the original model, before slicing any upstream inputs. Sorting
    # keeps the original channel order, including channel-sized flatten blocks.
    scores = layer.weight.detach().flatten(1).norm(p=1, dim=1)
    return scores.topk(count - removed).indices.sort().values


def prune_vgg_channels(base, ratio, feature_indices=None, classifier_indices=(),
                       *, return_reference=False):
    """Copy and compact selected conv outputs and hidden Linear outputs.

    None selects every convolution, including the last. Classifier indices may
    select hidden Linear layers, but never the class outputs. Each trial ranks
    L1 norms independently on ``base``; the input model is left intact. The
    optional full-size masked model is for numerical equivalence checks only.
    """
    if not math.isfinite(ratio) or not 0 <= ratio < 1:
        raise ValueError("ratio must be finite and in [0, 1)")
    conv_indices = [i for i, layer in enumerate(base.features) if isinstance(layer, nn.Conv2d)]
    linear_indices = [i for i, layer in enumerate(base.classifier) if isinstance(layer, nn.Linear)]
    if not conv_indices or not linear_indices:
        raise ValueError("Expected VGG features and a Linear classifier")
    selected_conv = set(conv_indices if feature_indices is None else feature_indices)
    selected_linear = set(classifier_indices)
    if not selected_conv <= set(conv_indices):
        raise ValueError("feature_indices must select convolution indices")
    if not selected_linear <= set(linear_indices[:-1]):
        raise ValueError("classifier_indices must select hidden Linear layers; preserve class outputs")
    if any(not isinstance(layer, (nn.Conv2d, nn.ReLU, nn.MaxPool2d, nn.Identity))
           for layer in base.features):
        raise ValueError("Only ungrouped, non-BN sequential VGG features are supported")
    if any(not isinstance(layer, (nn.Linear, nn.ReLU, nn.Dropout, nn.Identity))
           for layer in base.classifier):
        raise ValueError("Only a sequential VGG classifier is supported")
    previous_channels = base.features[conv_indices[0]].in_channels
    for index in conv_indices:
        layer = base.features[index]
        if layer.groups != 1 or layer.in_channels != previous_channels:
            raise ValueError("Expected matching, ungrouped convolutions")
        previous_channels = layer.out_channels
    if not isinstance(base.avgpool, nn.AdaptiveAvgPool2d):
        raise ValueError("Expected VGG AdaptiveAvgPool2d before flatten")
    pool_size = base.avgpool.output_size
    pool_size = (pool_size, pool_size) if isinstance(pool_size, int) else pool_size
    if any(size is None for size in pool_size):
        raise ValueError("Adaptive pool output size must be fixed")
    block_size = math.prod(pool_size)
    previous_features = previous_channels * block_size
    for index in linear_indices:
        layer = base.classifier[index]
        if layer.in_features != previous_features:
            raise ValueError("Classifier dimensions do not match flattened VGG channels")
        previous_features = layer.out_features

    with torch.no_grad():
        conv_keep = {i: _keep_outputs(base.features[i], ratio, i in selected_conv)
                     for i in conv_indices}
        linear_keep = {i: _keep_outputs(base.classifier[i], ratio, i in selected_linear)
                       for i in linear_indices}
        compact = copy.deepcopy(base).eval()
        inputs = torch.arange(base.features[conv_indices[0]].in_channels,
                              device=base.features[conv_indices[0]].weight.device)
        for index in conv_indices:
            old, outputs = base.features[index], conv_keep[index]
            if len(inputs) != old.in_channels or len(outputs) != old.out_channels:
                new = nn.Conv2d(
                    len(inputs), len(outputs), old.kernel_size, stride=old.stride,
                    padding=old.padding, dilation=old.dilation, bias=old.bias is not None,
                    padding_mode=old.padding_mode, device=old.weight.device, dtype=old.weight.dtype,
                )
                new.weight.copy_(old.weight.index_select(0, outputs).index_select(1, inputs))
                if old.bias is not None:
                    new.bias.copy_(old.bias[outputs])
                compact.features[index] = new
            inputs = outputs

        # NCHW flatten stores all pooled spatial values for each channel together.
        inputs = (inputs[:, None] * block_size
                  + torch.arange(block_size, device=inputs.device)).flatten()
        for index in linear_indices:
            old, outputs = base.classifier[index], linear_keep[index]
            if len(inputs) != old.in_features or len(outputs) != old.out_features:
                new = nn.Linear(len(inputs), len(outputs), bias=old.bias is not None,
                                device=old.weight.device, dtype=old.weight.dtype)
                new.weight.copy_(old.weight.index_select(0, outputs).index_select(1, inputs))
                if old.bias is not None:
                    new.bias.copy_(old.bias[outputs])
                compact.classifier[index] = new
            inputs = outputs

        if not return_reference:
            return compact
        reference = copy.deepcopy(base).eval()
        for container, keeps in ((reference.features, conv_keep), (reference.classifier, linear_keep)):
            for index, keep in keeps.items():
                layer = container[index]
                removed = torch.ones(layer.weight.shape[0], dtype=torch.bool, device=layer.weight.device)
                removed[keep] = False
                layer.weight[removed] = 0
                if layer.bias is not None:
                    layer.bias[removed] = 0
        return compact, reference


def vgg_layer_summary(network):
    """JSON-safe per-layer dimensions, including im2col rows for every conv."""
    rows = []
    for name, layer in network.named_modules():
        if isinstance(layer, nn.Conv2d):
            rows.append({"name": name, "type": "Conv2d", "inputs": layer.in_channels,
                         "outputs": layer.out_channels,
                         "im2col_rows": layer.in_channels * math.prod(layer.kernel_size)})
        elif isinstance(layer, nn.Linear):
            rows.append({"name": name, "type": "Linear", "inputs": layer.in_features,
                         "outputs": layer.out_features})
    return rows
