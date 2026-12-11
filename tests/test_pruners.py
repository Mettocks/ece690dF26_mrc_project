import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import vgg11_bn, vgg16

from src.pruning.pruners import ChanStructPruner

# Any input of 32x32 or more works: VGG's adaptive avgpool always gives 7x7.
SMALL_INPUT = (2, 3, 32, 32)


def random_bn_stats(model):
    """Give BatchNorm layers nontrivial stats so slicing errors would show."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_()
                m.running_var.uniform_(0.5, 2.0)
                m.weight.normal_()
                m.bias.normal_()
    return model


def masked_reference(model, pruner):
    """Dense copy of model where every removed channel is forced to output zero."""
    ref = copy.deepcopy(model).eval()
    modules = list(ref.named_modules())
    names = [n for n, _ in modules]
    with torch.no_grad():
        for name, keep in pruner.keep_indices.items():
            conv = dict(modules)[name]
            drop = torch.ones(conv.out_channels, dtype=torch.bool)
            drop[keep] = False
            conv.weight[drop] = 0
            if conv.bias is not None:
                conv.bias[drop] = 0
            for _, m in modules[names.index(name) + 1:]:
                if isinstance(m, nn.Conv2d):
                    break
                if isinstance(m, nn.BatchNorm2d):
                    m.weight[drop] = 0
                    m.bias[drop] = 0
                    break
    return ref


def mixed_ratios(n):
    """Includes zero ratios, a pruned conv followed by an unpruned one, and a pruned last conv."""
    return ([0.0] + [0.25, 0.5, 0.0, 0.3] * 4)[:n]


@pytest.fixture(scope="module", params=[vgg16, vgg11_bn], ids=["vgg16", "vgg11_bn"])
def model(request):
    torch.manual_seed(0)
    return random_bn_stats(request.param(weights=None)).eval()


def test_ratio_validation(model):
    pruner = ChanStructPruner(model)
    n = len(pruner.conv_layers())
    assert pruner.get_pruning_ratios() == [0.0] * n
    with pytest.raises(ValueError):
        pruner.set_pruning_ratios([0.1] * (n - 1))
    with pytest.raises(ValueError):
        pruner.set_pruning_ratios([1.0] * n)
    with pytest.raises(ValueError):
        pruner.set_pruning_ratios([-0.1] * n)
    pruner.set_uniform_ratio(0.4, skip_first=True)
    assert pruner.get_pruning_ratios() == [0.0] + [0.4] * (n - 1)


def test_prune_before_finetune_raises(model):
    with pytest.raises(RuntimeError):
        ChanStructPruner(model).finetune([])


def test_zero_ratios_are_identity(model):
    pruned = ChanStructPruner(model).prune()
    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(pruned(x), model(x))


def test_compact_matches_masked_reference(model):
    original = copy.deepcopy(model.state_dict())
    pruner = ChanStructPruner(model)
    pruner.set_pruning_ratios(mixed_ratios(len(pruner.conv_layers())))
    pruned = pruner.prune()

    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(pruned(x), masked_reference(model, pruner)(x),
                                   rtol=1e-4, atol=1e-4)
    # The input model is left untouched.
    for key, value in model.state_dict().items():
        assert torch.equal(value, original[key])
    assert pruner.parameter_count(pruned) < pruner.parameter_count(model)


def test_channel_counts_and_wiring(model):
    pruner = ChanStructPruner(model)
    ratios = mixed_ratios(len(pruner.conv_layers()))
    pruner.set_pruning_ratios(ratios)
    pruned = pruner.prune()

    previous_out = 3
    for row, ratio in zip(pruner.summary(), ratios):
        expected = max(1, row["out_before"] - round(ratio * row["out_before"]))
        assert row["out_after"] == expected
        assert row["in_after"] == previous_out
        previous_out = row["out_after"]
    for m in pruned.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert m.weight.shape == m.running_mean.shape
    assert pruned.classifier[0].in_features == previous_out * 7 * 7


def test_keeps_highest_l1_channels():
    conv = nn.Conv2d(1, 4, 1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.tensor([3.0, -0.5, 1.0, -2.0]).view(4, 1, 1, 1))
    pruner = ChanStructPruner(nn.Sequential(conv))
    assert pruner.select_channels(conv, 0.5).tolist() == [0, 3]  # Sorted, largest |w|.
    assert pruner.select_channels(conv, 0.99).tolist() == [0]    # Never empty.


def test_finetune_and_evaluate_run():
    torch.manual_seed(0)
    model = vgg11_bn(weights=None, num_classes=4).eval()
    pruner = ChanStructPruner(model)
    pruner.set_uniform_ratio(0.5)
    pruner.prune()
    data = TensorDataset(torch.randn(8, 3, 32, 32), torch.randint(0, 4, (8,)))
    loader = DataLoader(data, batch_size=4)
    history = pruner.finetune(loader, epochs=1, lr=1e-3, val_loader=loader)
    assert len(history) == 1
    assert history[0]["train"]["samples"] == 8
    metrics = pruner.evaluate(loader)
    assert metrics["samples"] == 8 and 0 <= metrics["top1"] <= 100
    assert not pruner.pruned_model.training


def test_checkpoint_roundtrip(model, tmp_path):
    from src.pruning.checkpoint import load_pruned, save_pruned

    arch = "vgg11_bn" if any(isinstance(m, nn.BatchNorm2d) for m in model.modules()) else "vgg16"
    pruner = ChanStructPruner(model)
    pruner.set_pruning_ratios(mixed_ratios(len(pruner.conv_layers())))
    pruned = pruner.prune()
    path = save_pruned(tmp_path / "run" / "model.pt", pruned, arch=arch, ratios=pruner.get_pruning_ratios())
    reloaded, meta = load_pruned(path, with_metadata=True)
    assert meta["ratios"] == pruner.get_pruning_ratios()
    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(x), pruned(x))


def test_load_any_reads_every_checkpoint_format(tmp_path):
    """Training checkpoints, save_pruned files and bare state dicts all load (CIFAR-100 head)."""
    from src.pruning.checkpoint import load_any, save_pruned

    torch.manual_seed(0)
    pruner = ChanStructPruner(vgg16(weights=None, num_classes=100).eval())
    pruner.set_uniform_ratio(0.75)                      # small files, and non-stock shapes
    pruned = pruner.prune().eval()
    state = pruned.state_dict()
    config = {"image_size": 224, "seed": 3, "holdout": 5000}
    paths = {
        "train": tmp_path / "best.pt",
        "pruned": save_pruned(tmp_path / "model.pt", pruned, arch="vgg16", ratios=[0.75]),
        "bare": tmp_path / "bare.pt",
    }
    torch.save({"model": state, "config": config, "classes": [str(i) for i in range(100)]}, paths["train"])
    torch.save(state, paths["bare"])

    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = pruned(x)
        for kind, path in paths.items():
            model, arch, cfg = load_any(path)
            assert arch == "vgg16" and not model.training
            assert model.classifier[-1].out_features == 100
            torch.testing.assert_close(model(x), expected)
            assert cfg == {"train": config, "pruned": {"ratios": [0.75]}, "bare": {}}[kind]
