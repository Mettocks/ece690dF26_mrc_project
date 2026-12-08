import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import vgg11_bn, vgg16

from src.pruning.checkpoint import load_pruned, save_pruned
from src.pruning.he_cost import conv_packings, copy_count, model_cost, totals
from src.pruning.pruners import PrunePermutePackPruner

SMALL_INPUT = (2, 3, 32, 32)


@pytest.fixture(scope="module", params=[vgg16, vgg11_bn], ids=["vgg16", "vgg11_bn"])
def model(request):
    torch.manual_seed(0)
    m = request.param(weights=None).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_()
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.normal_()
                mod.bias.normal_()
    return m


def make_pruner(model, ratio=0.5, row_ratio=0.1, **kwargs):
    pruner = PrunePermutePackPruner(model, input_shape=SMALL_INPUT, **kwargs)
    pruner.set_uniform_ratio(ratio, row_ratio=row_ratio, skip_first=True)
    return pruner


def test_copy_count_matches_packer():
    assert copy_count(196, 16384) == 83
    assert copy_count(8192, 16384) == 2
    assert copy_count(8193, 16384) == 1
    assert copy_count(50176, 16384) == 1


def test_dense_vgg16_counts():
    costs = model_cost(vgg16(weights=None), (1, 3, 224, 224))
    first, last = costs[0], costs[-1]
    assert (first["chunks"], first["copies"], first["input_cts"]) == (4, 1, 27 * 4)
    assert (last["copies"], last["input_cts"], last["result_cts"]) == (83, 4608, 7)
    assert totals(costs)["input_cts"] == 35244


def test_permutation_preserves_function(model):
    x = torch.randn(SMALL_INPUT)
    ref = copy.deepcopy(model)
    g = torch.Generator().manual_seed(1)
    for name, conv in PrunePermutePackPruner(model).conv_layers(ref):
        PrunePermutePackPruner.permute_channels(
            ref, name, torch.randperm(conv.out_channels, generator=g))
    with torch.no_grad():
        torch.testing.assert_close(ref(x), model(x), rtol=1e-4, atol=1e-5)


def test_pruned_model_equals_permuted_masked_original(model):
    pruner = make_pruner(model)
    before = copy.deepcopy(model.state_dict())
    pruned = pruner.prune()
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), "original model changed"

    ref = copy.deepcopy(model)
    for name, perm in pruner.permutations.items():
        PrunePermutePackPruner.permute_channels(ref, name, perm)
    with torch.no_grad():
        for name, conv in pruner.conv_layers(ref):
            conv.weight.mul_(pruner.masks[name].view_as(conv.weight))
    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(pruned(x), ref(x))
    for name, conv in pruner.conv_layers(pruned):
        assert not conv.weight[~pruner.masks[name].view_as(conv.weight)].any()


def test_stages_and_row_budget(model):
    pruner = make_pruner(model, ratio=0.5, row_ratio=0.25)
    pruner.prune()
    stage = pruner.stage_totals()
    assert list(stage) == list(PrunePermutePackPruner.STAGES)
    assert stage["dense"]["input_cts"] == stage["prune"]["input_cts"]
    assert stage["permute"]["ct_pt_mults"] <= stage["prune"]["ct_pt_mults"]
    assert stage["expand"]["ct_pt_mults"] == stage["pack"]["ct_pt_mults"]
    assert stage["expand"]["weights_kept"] >= stage["pack"]["weights_kept"]
    for row in pruner.summary()[1:]:
        assert row["rows_kept"] <= row["K"] - round(0.25 * row["K"])
    # The cost of the actual pruned weights matches the bookkeeping.
    assert totals(model_cost(pruner.pruned_model, SMALL_INPUT)) == stage["expand"]


def test_expanded_masks_are_whole_tiles(model):
    pruner = make_pruner(model, ratio=0.7, row_ratio=0.0, tile_threshold=0.5)
    pruner.prune()
    for p in conv_packings(pruner.pruned_model, SMALL_INPUT):
        mask = pruner.masks[p.name]
        groups = torch.nn.functional.pad(mask, (0, 0, 0, p.groups * p.copies - p.c))
        groups = groups.view(p.groups, p.copies, p.k)[:, : min(p.copies, p.c)]
        assert (groups.all(dim=1) | ~groups.any(dim=1)).all()


def test_channel_permutation_recovers_clusters():
    g = torch.Generator().manual_seed(0)
    size, groups, k = 8, 8, 100
    support = torch.rand(groups, k, generator=g) < 0.3
    mask = support.repeat_interleave(size, 0)[torch.randperm(size * groups, generator=g)]
    perm = PrunePermutePackPruner.channel_permutation(mask, size)
    assign = torch.arange(size * groups) // size
    assert sorted(perm.tolist()) == list(range(size * groups))
    assert PrunePermutePackPruner._tile_count(mask[perm], assign, groups) == int(support.sum())
    noisy = mask ^ (torch.rand(mask.shape, generator=g) < 0.05)
    perm = PrunePermutePackPruner.channel_permutation(noisy, size)
    assert (PrunePermutePackPruner._tile_count(noisy[perm], assign, groups)
            <= PrunePermutePackPruner._tile_count(noisy, assign, groups))


def test_finetune_keeps_pruned_weights_zero():
    torch.manual_seed(0)
    model = vgg16(weights=None, num_classes=4).eval()
    pruner = make_pruner(model, ratio=0.6, row_ratio=0.2)
    pruner.prune()
    data = TensorDataset(torch.randn(4, 3, 32, 32), torch.randint(0, 4, (4,)))
    loader = DataLoader(data, batch_size=2)
    before = {n: c.weight.detach().clone() for n, c in pruner.conv_layers(pruner.pruned_model)}
    pruner.finetune(loader, epochs=1, lr=1e-2, weight_decay=1e-2)
    changed = False
    for name, conv in pruner.conv_layers(pruner.pruned_model):
        mask = pruner.masks[name].view_as(conv.weight)
        assert not conv.weight[~mask].any()
        changed |= not torch.equal(conv.weight[mask], before[name][mask])
    assert changed


def test_checkpoint_round_trip(tmp_path, model):
    pruner = make_pruner(model)
    pruned = pruner.prune()
    arch = "vgg16" if len(pruner.conv_layers()) == 13 else "vgg11_bn"
    path = save_pruned(tmp_path / "hepex.pt", pruned, arch=arch, pruner="hepex")
    loaded = load_pruned(path)
    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), pruned(x))
