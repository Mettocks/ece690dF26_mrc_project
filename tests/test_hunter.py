import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import vgg11_bn, vgg16

from src.pruning.checkpoint import load_pruned, save_pruned
from src.pruning.he_cost import conv_packings, model_cost, tile_nonzero, totals
from src.pruning.pruners import HEStructuredPruner, HunterPruner

SMALL_INPUT = (2, 3, 32, 32)   # 32 px: copies > 1 from the first conv on.


@pytest.fixture(scope="module", params=[vgg16, vgg11_bn], ids=["vgg16", "vgg11_bn"])
def model(request):
    torch.manual_seed(0)
    m = request.param(weights=None, num_classes=10).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_()
                mod.running_var.uniform_(0.5, 2.0)
    return m


def make(model, internal=0.25, external=0.0, diagonal=0.0, **kwargs):
    pruner = HunterPruner(model, input_shape=SMALL_INPUT, **kwargs)
    pruner.set_uniform_ratio(internal, external, diagonal, skip_first=True)
    return pruner


def tiny_loader(n=4):
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(n, *SMALL_INPUT[1:], generator=g),
                         torch.randint(0, 10, (n,), generator=g))
    return DataLoader(data, batch_size=2)


def test_alias_and_validation(model):
    assert HEStructuredPruner is HunterPruner
    pruner = HunterPruner(model)
    n = len(pruner.conv_layers())
    with pytest.raises(ValueError):
        pruner.set_pruning_ratios([0.1] * (n - 1))
    with pytest.raises(ValueError):
        pruner.set_pruning_ratios([1.0] * n)
    with pytest.raises(ValueError):
        pruner.set_steps(0)
    with pytest.raises(RuntimeError):
        pruner.summary()


def test_zero_ratios_are_identity(model):
    pruned = make(model, 0.0).prune()
    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(pruned(x), model(x))


def test_original_model_untouched(model):
    before = copy.deepcopy(model.state_dict())
    make(model, 0.5, 0.3, 0.6).prune()
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_row_budget_is_exact_and_counts_match_weights(model):
    pruner = make(model, 0.25)
    pruned = pruner.prune()
    for i, cost in enumerate(pruner.stage_costs["internal"]):
        expected = cost["K"] if i == 0 else cost["K"] - round(0.25 * cost["K"])
        assert cost["rows_kept"] == expected, cost["name"]
    # Counts from the actual zeros equal the pruner's bookkeeping.
    assert totals(model_cost(pruned, SMALL_INPUT)) == pruner.stage_totals()["diagonal"]
    # Pruned rows are whole: every weight of a dropped row is zero.
    for name, conv in pruner.conv_layers(pruned):
        w = conv.weight.reshape(conv.out_channels, -1)
        dead = ~pruner.masks[name].any(dim=0)
        assert (w[:, dead] == 0).all()


def test_rows_dropped_are_the_weakest():
    torch.manual_seed(0)
    mask = torch.ones(4, 6, dtype=torch.bool)
    weight = torch.ones(4, 6)
    weight[:, 2] = 0.01
    weight[:, 4] = 0.02
    out = HunterPruner.prune_rows(HunterPruner(vgg11_bn(weights=None)), mask, weight, 2, 2 / 6)
    assert out.any(dim=0).tolist() == [True, True, False, True, False, True]


def test_groups_and_tiles(model):
    pruner = make(model, 0.2, 0.25, 0.5)
    pruner.prune()
    packings = {p.name: p for p in conv_packings(model, SMALL_INPUT)}
    totals_ = pruner.stage_totals()
    assert totals_["external"]["result_cts"] <= totals_["internal"]["result_cts"]
    assert totals_["diagonal"]["ct_pt_mults"] < totals_["external"]["ct_pt_mults"]
    # Later phases never bring back rows that the internal phase removed.
    assert totals_["diagonal"]["input_cts"] <= totals_["internal"]["input_cts"]
    for i, (name, mask) in enumerate(pruner.masks.items()):
        if i == 0:
            continue
        p = packings[name]
        tiles = tile_nonzero(mask, p.copies)
        groups_alive = int(tiles.any(dim=1).sum())
        assert groups_alive <= p.groups - round(0.25 * p.groups)
        assert int(tiles.sum()) <= tiles.numel() - round(0.5 * tiles.numel())
        # A tile is either whole or empty (structures, not single weights).
        padded = torch.zeros(p.groups * p.copies, p.k, dtype=torch.bool)
        padded[:p.c] = mask
        per_tile = padded.view(p.groups, p.copies, p.k).sum(dim=1)
        full = torch.full((p.groups,), p.copies)
        full[-1] = p.c - p.copies * (p.groups - 1)
        assert ((per_tile == 0) | (per_tile == full[:, None])).all()


def test_keeps_at_least_one_structure(model):
    pruner = make(model, 0.99, 0.99, 0.99)
    pruned = pruner.prune()
    for cost in pruner.stage_costs["diagonal"]:
        assert cost["rows_kept"] >= 1 and cost["tiles_kept"] >= 1 and cost["result_cts"] >= 1
    with torch.no_grad():
        assert torch.isfinite(pruned(torch.randn(SMALL_INPUT))).all()


def test_progressive_stages_finetune_and_keep_masks(model):
    pruner = make(model, 0.3, 0.2, 0.0, steps=3)
    pruner.set_stage_finetune(tiny_loader(), max_batches=1, lr=1e-3)
    pruned = pruner.prune()
    # internal x3 + external x3, minus the final stage (fine-tuned by the caller).
    assert [(h["phase"], h["step"]) for h in pruner.stage_history] == \
        [("internal", 1), ("internal", 2), ("internal", 3), ("external", 1), ("external", 2)]
    counts = pruner.stage_totals()["diagonal"]
    history = pruner.finetune(tiny_loader(), epochs=1, lr=1e-2, val_loader=tiny_loader())
    assert history[0]["val"]["samples"] == 4
    assert totals(model_cost(pruned, SMALL_INPUT)) == counts


def test_checkpoint_round_trip(tmp_path, model):
    pruner = make(model, 0.25, 0.1)
    pruned = pruner.prune()
    arch = "vgg11_bn" if any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) else "vgg16"
    path = save_pruned(tmp_path / "model.pt", pruned, arch=arch, ratios=pruner.get_all_ratios())
    loaded, meta = load_pruned(path, with_metadata=True)
    x = torch.randn(SMALL_INPUT)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), pruned(x))
    assert meta["ratios"]["external"] == pruner.get_all_ratios()["external"]
